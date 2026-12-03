'''
`relational/contracts.py` and the driver vocabulary: a family accepts by shape and names the
roles it requires and lists as optional; a role says its side, what its places stand for and what it needs;
a driver holds exactly one choice; a backend serves one family -- in a toy place of plain
strings, so the families are shown generic in the place.
'''

from toy_places import Segmented
from dataclasses import dataclass

import pytest

from cottax.core import ConditionalNode, Graph
from cottax.core.frozen import OrderedMap
from cottax.relational import Min, Objective
from cottax.core.conditional import (
    ConditionItself, Driver, DriverFamily, PerCondition, PerUnknown, Reassign, Side, Start, Steps, driven,
    driving_violations,
)
from cottax.core.conditional.driver import NotNamed, RoleMissing
from cottax.core.conditional.node import NotAccepted
from cottax.core.conditional.assign import RoleDropped
from cottax.relational.contracts import (
    ConstrainedMinimisation, FixedPointIteration, Minimisation, RootFinding, Scales,
)
from cottax.ode.contracts import Integration, Times, Trajectory
from cottax.consumers.execution.interface import DriverImplementation
from cottax.consumers.execution.refusals import ImplementsAnother, NotSupported
from cottax.consumers.execution.run import check_implements_its_driver
from cottax.core.realisation import implemented
from cottax.relational import Eq, Le, Relation, RelationalCondition, is_fixed_point
from graphs import refusals as op_refusals


@dataclass(frozen=True)
class Word(Segmented):
    '''A place as a tuple of strings: the whole of `Place`.'''

    segments : tuple[str, ...]

    def __str__(self) -> str:
        return '.'.join(self.segments)


def W(s: str) -> Word:
    return Word(tuple(s.split('.')))


U, V, G, R, F, C = map(W, ('u', 'v', 'g', 'r', 'f', 'c'))

ROOT_FIND   = RelationalCondition((Relation(R, None, Eq),), (), (U,), ())
FIXED_POINT = RelationalCondition((Relation(U, G, Eq), Relation(V, G, Eq)), (), (U, V), ())
MINIMISE    = RelationalCondition((), (Objective(F, Min),), (U,), ())
CONSTRAINED = RelationalCondition((Relation(C, None, Le),), (Objective(F, Min),), (U, V), ())

SHAPES = {'root find': ROOT_FIND, 'fixed point': FIXED_POINT,
          'minimise': MINIMISE, 'constrained': CONSTRAINED}

ACCEPTED = {
    RootFinding:             {'root find', 'fixed point'},
    FixedPointIteration:     {'fixed point'},
    Minimisation:            {'minimise'},
    ConstrainedMinimisation: {'minimise', 'constrained'},
}


def slots(family: type[DriverFamily], node: RelationalCondition, optional_chosen: tuple = ()) -> OrderedMap:
    '''The roles of a driver choosing `optional_chosen`, each at its namespace: a place per entry of its
    `index`, named after the unknown it stands for, or `p` for the problem as a whole.'''
    def at(role):
        return tuple(W(f'^{role.__name__.lower()}.{"p" if s is ConditionItself else s}')
                     for s in role.index(node))
    return OrderedMap((r, at(r)) for r in family.roles_for(optional_chosen))


# ---------------------------------------------------------------- the roles

def test_the_shipped_roles_say_their_side_and_what_their_places_stand_for():
    '''A start for each unknown, given; the steps for the problem as a whole, reported; a
    trajectory per state, reported, bringing the times it is saved at.'''
    assert [r.index(FIXED_POINT) for r in (Start, Steps)] == [(U, V), (ConditionItself,)]
    assert [r.side for r in (Start, Steps, Scales, Times, Trajectory)] == \
           [Side.IN, Side.OUT, Side.IN, Side.IN, Side.OUT]
    assert Trajectory.needs == (Times,) and Start.needs == ()
    assert issubclass(Start, PerUnknown) and issubclass(Steps, PerCondition)


def test_a_role_is_never_a_value():
    with pytest.raises(TypeError, match='marker, not a value'):
        Start()


@pytest.mark.parametrize('body, match', [
    ('class X(Start):\n    side = Side.OUT', 'rebinds side'),
    ('class X(PerUnknown):\n    side = Side.IN\n    needs = (Start,)', 'only a report'),
    ('class X(PerUnknown):\n    side = Side.OUT\n    needs = (Steps,)', 'no concrete data'),
], ids=['flipping a side', 'data needing data', 'needing a report'])
def test_a_role_is_refused_when_its_class_is_made(body, match):
    with pytest.raises(TypeError, match=match):
        exec(body, {'Start': Start, 'Steps': Steps, 'PerUnknown': PerUnknown, 'Side': Side})


def test_a_subclass_of_a_role_is_another_role():
    '''Roles are matched by identity: a subclass inherits its parent's side, index and needs,
    and is a role of its own -- one a family naming the parent does not name.'''
    class Warm(Start):
        pass
    assert Warm.side is Side.IN and Warm not in RootFinding.roles()


def test_a_level_without_a_side_is_no_role_to_place():
    '''`PerUnknown` says what places stand for, nothing more: abstract until a role binds its
    side, and a family naming it is refused.'''
    with pytest.raises(TypeError, match='no concrete role'):
        class Bare(DriverFamily):
            accepts = staticmethod(bool)
            optional = (PerUnknown,)


# ---------------------------------------------------------------- the families

@pytest.mark.parametrize('family, accepted', ACCEPTED.items(),
                         ids=[family.__name__ for family in ACCEPTED])
def test_a_family_accepts_its_shapes_and_refuses_the_rest(family, accepted):
    assert {name for name, node in SHAPES.items() if family.accepts(node)} == accepted


def test_an_iteration_refuses_a_fixed_point_without_one_update_per_unknown():
    '''`u = g`, `u = c` is a fixed point, but an iteration has two updates for `u` and
    none for `v`: root finding answers it, an iteration does not.'''
    twice = RelationalCondition((Relation(U, G, Eq), Relation(U, C, Eq)), (), (U, V), ())
    once  = RelationalCondition((Relation(U, G, Eq),), (), (U, V), ())
    for node in (twice, once):
        assert is_fixed_point(node) and RootFinding.accepts(node)
        assert not FixedPointIteration.accepts(node)
        assert [type(v) for v in driving_violations(ConditionalNode(node), FixedPointIteration,
                                                    slots(FixedPointIteration, node))
                ] == [NotAccepted]


def test_a_family_is_a_class_never_a_value():
    for family in ACCEPTED:
        with pytest.raises(TypeError, match='marker, not a value'):
            family()


def test_the_families_declare_what_they_take_and_offer():
    '''Every family requires a `Start` and lists `Steps` as optional; a constrained
    minimisation `Scales` too. Nothing is a flag: an optional role is asked for by placing it.'''
    assert [(f.requires, f.optional) for f in ACCEPTED] == [
        ((Start,), (Steps,)), ((Start,), (Steps,)), ((Start,), (Steps,)),
        ((Start,), (Scales, Steps)),
    ]
    assert [f.roles_for((Steps,)) for f in ACCEPTED] == [(Start, Steps)] * 4
    assert Integration.roles_for(()) == () and Integration.roles_for((Trajectory,)) == (Trajectory, Times)
    assert Integration.optional == Integration.roles() == (Trajectory, Times)


@pytest.mark.parametrize('body, match', [
    ('requires = (Steps,)', 'reports'),
    ('requires, optional = (Start,), (Start,)', 'twice'),
    ('optional = (Trajectory,)', 'does not list'),
], ids=['taking a report', 'naming a role twice', 'leaving a need unlisted'])
def test_a_family_is_refused_when_its_class_is_made(body, match):
    with pytest.raises(TypeError, match=match):
        exec(f'class X(DriverFamily):\n    accepts = staticmethod(bool)\n    {body}',
             {'DriverFamily': DriverFamily, 'Start': Start, 'Steps': Steps, 'Trajectory': Trajectory})


# ---------------------------------------------------------------- the driver

def test_a_driver_holds_exactly_one_choice():
    '''What it holds of the family's `optional` is what it chose; with it come what the family
    requires and what the chosen roles need. `Times` alone is a choice, an input left unread;
    a `Trajectory` without its `Times`, or a role the family does not name, is refused.'''
    t, x = W('t'), W('x')
    assert Driver(Integration, {Trajectory: (x,), Times: (t,)}).optional_chosen == (Trajectory, Times)
    assert Driver(Integration, {Times: (t,)}).optional_chosen == (Times,)
    for places, kind in ((OrderedMap({Steps: (t,)}), NotNamed),
                         (OrderedMap({Trajectory: (x,)}), RoleMissing)):
        with pytest.raises(ValueError) as e:
            Driver(Integration, places)
        assert type(e.value.violations[0]) is kind


def test_a_driven_node_reads_its_drivers_data_and_owns_its_reports():
    node = driven(ConditionalNode(FIXED_POINT), RootFinding, slots(RootFinding, FIXED_POINT, (Steps,)))
    assert node.reads_outside[-2:] == (W('^start.u'), W('^start.v'))
    assert node.owns_outside[-1:] == (W('^steps.p'),)


# ---------------------------------------------------------------- reassigning

def test_reassign_keeps_the_places_both_families_name():
    '''An iteration converted to root finding keeps its start and steps where they were.'''
    node = driven(ConditionalNode(FIXED_POINT), FixedPointIteration, slots(FixedPointIteration, FIXED_POINT, (Steps,)))
    graph = Graph({W('p'): node}, {})
    after = Reassign(W('p'), RootFinding).apply(graph)[W('p')]
    assert after.driver.family is RootFinding and after.driver.places == node.driver.places


def test_reassign_refuses_dropping_a_role_unless_named():
    node = driven(ConditionalNode(CONSTRAINED), ConstrainedMinimisation,
                  slots(ConstrainedMinimisation, CONSTRAINED, (Scales,)))
    graph = Graph({W('p'): node}, {})
    assert [type(v) for v in op_refusals(Reassign(W('p'), RootFinding), graph)] == [RoleDropped]
    assert [type(v) for v in op_refusals(Reassign(W('p'), RootFinding, drop=(Scales,)), graph)] \
        == [NotAccepted]


# ---------------------------------------------------------------- what serves a family

class Finds(DriverImplementation):
    '''Root finding, reporting its steps.'''
    family   = RootFinding
    supports = (Steps,)

    def __call__(self, posed, context, data):
        raise NotImplementedError


class Minimises(DriverImplementation):
    '''Constrained minimisation, supporting none of its optional roles.'''
    family = ConstrainedMinimisation

    def __call__(self, posed, context, data):
        raise NotImplementedError


def refusals(family, implementation, condition=ROOT_FIND, optional_chosen=()) -> list:
    node = driven(ConditionalNode(condition), family, slots(family, condition, optional_chosen))
    return [type(v) for v in check_implements_its_driver.node(W('p'),
                                                              implemented(node, implementation))]


def test_a_backend_serves_its_family_and_what_it_supports():
    assert refusals(RootFinding, Finds(), optional_chosen=(Steps,)) == []
    assert refusals(ConstrainedMinimisation, Minimises(), CONSTRAINED) == []
    assert refusals(ConstrainedMinimisation, Minimises(), CONSTRAINED, (Scales,)) == [NotSupported]
    assert refusals(FixedPointIteration, Finds(), FIXED_POINT) == [ImplementsAnother]


def test_a_backend_supporting_what_its_family_does_not_offer_is_refused_when_made():
    with pytest.raises(TypeError, match='does not list as optional'):
        class Wrong(Finds):
            supports = (Scales,)


def test_roles_for_refuses_an_ask_the_family_does_not_list_as_optional():
    '''Not dropped quietly: `Trajectory` is no choice of a root finding.'''
    with pytest.raises(ValueError, match="RootFinding is handed \\('Trajectory',\\)"):
        RootFinding.roles_for((Trajectory,))
