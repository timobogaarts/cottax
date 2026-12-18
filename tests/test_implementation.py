'''
`conditional/`'s driver and `implementation/` alone: the driver family, the driven node, the two
implemented finals and the edits putting each on, over `core` and nothing else.

Everything runs in a toy place of plain strings, with a condition node that holds no relation,
so the two legs are shown generic in the place *and* in the condition node: what a driven node reads is
`ConditionalNode`'s, and nothing here is jax, a path or a `AlgebraicCondition`. The toy
place is `test_core`'s written again rather than imported, since that module takes jax.
'''

import dataclasses
from toy_places import Segmented
from proofs import recalled

import copy
import pickle
import inspect
from dataclasses import dataclass

import pytest
from graphs import raised, refusals, driven as with_driver

from cottax.core import (
    AbstractConditionalNode, ChoosesUnknowns, Condition, ConditionalNode, FunctionalNode, Graph, Rename, Replace,
    violations,
)
from cottax.core.maths.definition import relabelled
from cottax.core.refusal_kinds import OwnsInsideDriven
from cottax.core.implementation.implemented import ImplementationWithoutDriver
from cottax.algebraic.rewrites import Undetermine
from cottax.core import Minting, PlaceOfNode
from cottax.core.frozen import OrderedMap, answers
from cottax.core.conditional import AssignDriver, Driven, UnassignDriver, Driver, DriverChoice
from cottax.core.conditional import ConditionItself, DriverFamily, PerCondition, PerUnknown, Role, Side
from cottax.core.conditional.driver import (
    NotNamed, RoleListedTwice, RoleMissing, RoleUnfinished, RequiresAReport,
)
from cottax.core.conditional.node import IndexRepeats, NotAccepted, RoleMisplaced, RoleNotHeld
from cottax.core.conditional.ops import DrivenTwice, NotAConditionalNode, NotDriven
from cottax.core.conditional.proof import Undriven
from cottax.core.implementation import (
    Implement, check_implementation_fits, implemented, Implemented, Unimplement,
    implementation_of, is_implemented,
)
from cottax.core.implementation.proof import NoImplementation
from cottax.core.plan.composite_ops import (
    AttributeAlreadySet, AttributeNotSet, NoAttributeNamed,
)


# ---------------------------------------------------------------- a toy place

@dataclass(frozen=True)
class Word(Segmented):
    '''A place as a tuple of strings: the whole of `Place`.'''

    segments : tuple[str, ...]

    def __str__(self) -> str:
        return '.'.join(self.segments)


def W(s: str) -> Word:
    return Word(tuple(s.split('.')))


@answers(Word)
class WordMinting(Minting):
    '''A purpose worn as its spelling, a leading segment: `^start.u`.'''
    def minted(self, m, word):  return Word((str(m), *word.segments))
    def mint_of(self, word):    return None
    def unminted(self, word):   return word


@answers(Word)
class WordPlaceOfNode(PlaceOfNode):
    '''A node name is a word too, and its own place.'''
    def place_of(self, node):   return node


class Holding(ChoosesUnknowns):
    '''A condition as bare tuples, no relation anywhere -- and reading outside too, so a
    node building its reads off the wrong one is caught.'''

    reads_inside  : tuple
    owns_inside   : tuple
    reads_outside : tuple = ()
    owns_outside  = ()

    def relabel(self, renaming):
        return Holding(relabelled(self.reads_inside, renaming),
                       relabelled(self.owns_inside, renaming), relabelled(self.reads_outside, renaming))

    def with_owns_inside(self, owns_inside):
        return dataclasses.replace(self, owns_inside=owns_inside)


def Holds(*fields, driver=None, **named) -> ConditionalNode:
    '''The condition node holding `Holding(*fields, **named)`, and `driver`.'''
    return ConditionalNode(Holding(*fields, **named), driver=driver)


# ---------------------------------------------------------------- toy roles and drivers

class Start(PerUnknown):
    '''Where each unknown starts.'''
    side = Side.IN

class Budget(PerCondition):
    '''How many steps the solve may take.'''
    side = Side.IN

class Steps(PerCondition):
    '''How many it took.'''
    side = Side.OUT


def single(statement) -> bool:
    '''What `Solo` answers: exactly one unknown.'''
    return len(statement.owns_inside) == 1


class Solo(DriverFamily):
    '''A family and nothing else: what it accepts, the data it requires, what is optional.'''
    accepts = staticmethod(single)
    requires = (Start, Budget)
    optional = (Steps,)


class Bare(DriverFamily):
    '''No roles: a driver that adds no edge.'''
    accepts = staticmethod(lambda statement: True)
    requires = ()


class Times(PerCondition):
    '''Where a history is saved: data a report needs of its own.'''
    side = Side.IN

class History(PerUnknown):
    '''Each unknown at every one of the `Times`.'''
    side, needs = Side.OUT, (Times,)


class Recording(DriverFamily):
    '''Offers a `History`, which needs the `Times` it is saved at, listed beside it.'''
    accepts = staticmethod(lambda statement: True)
    optional = (History, Times)


u, v, r, k, g = W('u'), W('v'), W('r'), W('k'), W('g')
NONE = OrderedMap()


def by_role(*pairs) -> OrderedMap:
    return OrderedMap(pairs)


def placed(unknowns=(u,), steps=True) -> OrderedMap:
    '''Where `Solo`'s roles sit for a problem over `unknowns`, `Steps` asked unless not.'''
    return by_role((Start, tuple(W(f'^start.{x}') for x in unknowns)), (Budget, (W('^budget.solve'),)),
                   *(((Steps, (W('^steps.solve'),)),) if steps else ()))


def graph():
    '''A body owning `r` from `u`, and the problem `r` holds over `u`.'''
    return Graph({W('body'): FunctionalNode((u,), (r,)),
                                                  W('solve'): Holds((r,), (u,))}, {})


def kinds(found) -> list[type]:
    return [type(x) for x in found]


# ---------------------------------------------------------------- the family

def test_a_condition_node_is_abstract():
    '''The level says what a rule reads -- `unknowns` and `conditions` -- and the finals
    are what carry them.'''
    with pytest.raises(TypeError, match='abstract'):
        AbstractConditionalNode()
    with pytest.raises(TypeError, match='abstract'):
        Condition()
    with pytest.raises(TypeError):
        ConditionalNode(reads=(r,), owns=(u,))


def test_a_family_is_a_class_and_nothing_runs():
    '''A family is never a value, so it holds no per-instance switch: what a driver is asked
    for is said by the roles placed on it.'''
    for family in (Solo, DriverFamily):
        with pytest.raises(TypeError, match='marker, not a value'):
            family()


def test_the_places_are_kept_by_role():
    '''Per role, its places; both sides flattened after the problem's own reads and owns --
    `reads`, not `conditions` -- and each place paired with what it stands for.'''
    node = with_driver(Holds((r,), (u,), (k,)), Solo, placed())
    assert node.driver.data    == by_role((Start, (W('^start.u'),)), (Budget, (W('^budget.solve'),)))
    assert node.driver.reports == by_role((Steps, (W('^steps.solve'),)))
    assert node.places_for(Start) == {u: W('^start.u')}
    assert node.places_for(Steps) == {ConditionItself: W('^steps.solve')}
    with pytest.raises(ValueError) as e:
        node.places_for(Role)
    assert type(e.value.violation) is RoleNotHeld
    assert node.reads   == (r, k, W('^start.u'), W('^budget.solve'))
    assert node.owns    == (u, W('^steps.solve'))
    # what every rule reads outside is the condition's and the driver's together
    assert (node.condition.reads_outside, node.reads_outside) == (
        (k,), (k, W('^start.u'), W('^budget.solve')))
    assert (node.condition.owns_outside, node.owns_outside) == ((), (W('^steps.solve'),))


def test_a_driven_node_is_its_condition_with_a_driver():
    '''The node keeps its condition as it was, and a driver with no roles adds no edge.'''
    node = with_driver(Holds((r,), (u,)), Bare, NONE)
    assert type(node) is ConditionalNode and node.condition == Holding((r,), (u,))
    assert (node.owns_inside, node.reads_inside) == ((u,), (r,))
    assert (node.reads, node.owns) == ((r,), (u,))


@pytest.mark.parametrize('statement, driver, places, found', [
    (Holds((r,), ()),     Solo, placed(()),     [NotAccepted]),
    (Holds((r,), (u, v)), Solo, placed((u, v)), [NotAccepted]),
])
def test_the_pairing_is_refused_by_kind(statement, driver, places, found):
    assert kinds(raised(with_driver, statement, driver, places))[:1] == found


@pytest.mark.parametrize('places, found', [
    (by_role((Start, (W('^start.u'),)), (Steps, (g,))),                       [RoleMissing]),
    (placed(steps=False),                                                      []),
    (by_role(*placed(steps=False).items(), (Times, (k,))),                    [NotNamed]),
    (by_role(*placed(steps=False).items(), (History, (g,)), (Times, (k,))),   [NotNamed]),
    (by_role((Start, ()), (Budget, (W('^budget.solve'),)), (Steps, (g,))),    [RoleMisplaced]),
    (by_role((Start, (W('^start.u'),)), (Budget, (g, k)), (Steps, (W('^steps.solve'),))), [RoleMisplaced]),
])
def test_the_required_roles_and_the_right_number_of_places(places, found):
    '''Every role it takes is given; an offer is optional, asked for by placing it; a role
    the family does not name is refused; each role sits at as many places as its `index` has
    entries.'''
    assert kinds(raised(with_driver, Holds((r,), (u,)), Solo, places)) == found


def test_a_report_may_need_data_of_its_own():
    '''`Recording` takes nothing, until a `History` is asked for: then the `Times` too.'''
    history, times = (History, (W('^history.u'),)), (Times, (W('^times'),))
    assert kinds(raised(with_driver, Holds((r,), (u,)), Recording, by_role())) == []
    assert kinds(raised(with_driver, Holds((r,), (u,)), Recording, by_role(history))) == [RoleMissing]
    assert kinds(raised(with_driver, Holds((r,), (u,)), Recording, by_role(times, history))) == []
    assert DriverChoice(Recording, ()).roles == ()
    assert DriverChoice(Recording, (History,)).roles == (History, Times)
    assert Recording.optional == Recording.roles() == (History, Times)


def test_a_driver_holds_the_roles_of_one_choice():
    '''A report's data is listed beside it, so it may be chosen alone -- an input left unread;
    a report without its data is refused as the driver is built.'''
    times, history = by_role((Times, (W('^times'),))), by_role((History, (W('^history'),)))
    assert kinds(raised(with_driver, Holds((r,), (u,)), Recording, times)) == []
    assert kinds(raised(with_driver, Holds((r,), (u,)), Recording, history)) == [RoleMissing]
    assert kinds(violations(AssignDriver, W('solve'), DriverChoice(Recording, (Times,)))) == []


def test_a_family_holds_together_or_is_never_made():
    '''What a family declares is checked as its class is made, whatever it would drive.'''
    yes = staticmethod(lambda statement: True)
    for body, found in ((dict(requires=(Role,)), RoleUnfinished),
                        (dict(requires=(Start,), optional=(Start,)), RoleListedTwice),
                        (dict(requires=(Start, Start)), RoleListedTwice),
                        (dict(requires=(Steps,)), RequiresAReport)):
        with pytest.raises(TypeError) as refused:
            type('Wrong', (DriverFamily,), {'accepts': yes, **body})
        assert type(refused.value.violation) is found
    class Optional(DriverFamily):
        '''Times given on their own, and brought with a `History`: both hold.'''
        accepts, optional = yes, (Times, History)
    assert DriverChoice(Optional, (History,)).roles == (Times, History) == DriverChoice(Optional, (History, Times)).roles


def test_the_order_places_are_written_in_is_the_drivers():
    '''As a graph's binding order is the graph's: a driver holds its roles as written, and the
    same choice written in another order is another value -- as valid, never sorted.'''
    backwards = OrderedMap(reversed(tuple(placed().items())))
    assert tuple(with_driver(Holds((r,), (u,)), Solo, backwards).driver.places) == tuple(backwards)
    assert with_driver(Holds((r,), (u,)), Solo, backwards) != with_driver(Holds((r,), (u,)), Solo, placed())


def test_a_driver_that_does_not_fit_is_never_built():
    '''Whether the driver fits is the node's own rule: built by hand, or rebuilt with a
    condition its driver no longer fits, the node is refused as it is made.'''
    with pytest.raises(ValueError, match='its `accepts` is `single`'):
        with_driver(Holds((r,), (u, v)), Solo, placed((u, v)))
    node = with_driver(Holds((r,), (u,)), Recording, by_role((Times, (W('^times'),)),
                                                             (History, (W('^history.u'),))))
    with pytest.raises(ValueError, match='takes 2 on this node'):
        dataclasses.replace(node, condition=Holding((r,), (u, v)))


def test_an_index_names_each_place_once():
    class Doubled(Role):
        side = Side.IN
        @classmethod
        def index(cls, condition):
            return (None, None)
    class Doubling(DriverFamily):
        accepts = staticmethod(lambda statement: True)
        requires = (Doubled,)
    found = raised(with_driver, Holds((r,), (u,)), Doubling, by_role((Doubled, (g, k))))
    assert kinds(found) == [IndexRepeats]


def test_a_condition_refused_for_what_it_states_is_refused_for_that_first():
    '''The driver's rules are asked once the condition passes its own: a condition
    determining and reading nothing is refused as empty when it is built, before any driver
    is attached, not as something `Solo` does not accept.'''
    from cottax.core.conditional import Driver
    from cottax.core.refusal_kinds import StatesNothing
    solo = Driver(Solo, placed(()))
    with pytest.raises(ValueError, match='an empty condition node'):
        Holds((), (), driver=solo)
    assert kinds(violations(Holding, (), ())) == [StatesNothing]


def test_what_a_driver_accepts_is_asked_of_the_condition_without_it():
    '''`accepts` sees the condition alone: neither the driver's places nor its name.'''
    seen = []
    class Spying(DriverFamily):
        accepts = staticmethod(lambda node: seen.append(node) or True)
        requires = (Start, Budget)
        optional = (Steps,)
    assert list(raised(with_driver, Holds((r,), (u,)), Spying, placed())) == []
    assert seen and all(type(n) is Holding and n.reads == (r,) for n in seen)
    with pytest.raises(ValueError) as refused:
        with_driver(Holds((r,), (u, v)), Solo, placed((u, v)))
    assert ' by ' not in str(refused.value)


def test_index_is_asked_of_the_role_class():
    '''A role is a class, so `index` is a class method, bound by its level.'''
    node = Holding((r,), (u, v))
    assert (Start.index(node), Budget.index(node)) == ((u, v), (ConditionItself,))
    assert inspect.isabstract(Role)


def test_the_refusal_names_the_predicate():
    with pytest.raises(ValueError, match='its `accepts` is `single`'):
        with_driver(Holds((r,), (u, v)), Solo, placed((u, v)))


def test_a_driven_node_hashes_and_pickles():
    '''A node is a jit cache key and a plan pickles.'''
    node = with_driver(Holds((r,), (u,)), Solo, placed())
    assert hash(node) == hash(with_driver(Holds((r,), (u,)), Solo, placed()))
    assert pickle.loads(pickle.dumps(node)) == node == copy.deepcopy(node)


def test_the_predicates_and_the_reprs():
    body = implemented(FunctionalNode((u,), (r,)), print)
    node = with_driver(Holds((r,), (u,)), Bare, NONE)
    assert is_implemented(body) and not is_implemented(node)
    assert node.driver is not None
    assert repr(node.driver) == 'Bare'


# ---------------------------------------------------------------- a rename

def test_a_rename_moves_the_place_and_keeps_the_role():
    '''A warm start pointed at another model's output is an ordinary rewire, and the
    slot it sits in is still `Start`.'''
    driven = AssignDriver(W('solve'), DriverChoice(Solo, (Steps,))).apply(graph())
    moved  = Rename(W('solve'), ((W('^start.u'), g),)).apply(driven)[W('solve')]
    assert moved.driver.data == by_role((Start, (g,)), (Budget, (W('^budget.solve'),)))


def test_renaming_an_unknown_moves_that_place_and_no_other():
    '''The places are stored, so a rename moves exactly what it names: `^start.u` is a
    place of its own and stays where it was.'''
    moved = with_driver(Holds((r,), (u,)), Solo, placed()).relabel({u: v})
    assert moved.owns_inside == (v,)
    assert moved.driver.places == placed()


def test_undrive_after_a_rename_takes_every_edge_with_it():
    g0     = graph()
    driven = AssignDriver(W('solve'), DriverChoice(Solo, (Steps,))).apply(g0)
    moved  = Rename(W('solve'), ((W('^start.u'), g),)).apply(driven)
    assert UnassignDriver(W('solve')).apply(moved)[W('solve')] == g0[W('solve')]


def driven_graph() -> Graph:
    '''`body` computes `r` from `u`; `solve` determines `u`, driven; `src` is unrelated.'''
    return Graph({
        W('body') : FunctionalNode((u, k), (r,)),
        W('solve'): with_driver(Holds((r,), (u,)), Bare, NONE),
        W('src')  : FunctionalNode((), (W('u0'),)),
    }, {})


def test_replace_puts_a_definition_the_caller_already_holds_in_place():
    g     = driven_graph()
    fresh = with_driver(Holds((r,), (u,)), Bare, NONE)
    after = Replace({W('solve'): fresh}).apply(g)
    assert after[W('solve')] is fresh
    assert after.nodes == g.nodes                       # in place: the binding did not move


def test_replace_and_rename_refuse_an_unbound_node():
    with pytest.raises(KeyError, match='not a node'):
        Replace({W('nope'): Holds((r,), (u,))}).apply(driven_graph())
    with pytest.raises(KeyError, match='not a node'):
        Rename(W('nope'), ((u, v),)).apply(driven_graph())


# ---------------------------------------------------------------- the edits

def test_assign_then_undrive_is_the_statement_again():
    g0     = graph()
    driven = AssignDriver(W('solve'), DriverChoice(Solo, (Steps,))).apply(g0)
    assert driven[W('solve')] == with_driver(g0[W('solve')], Solo, placed())
    assert UnassignDriver(W('solve')).apply(driven)[W('solve')] == g0[W('solve')]


def test_implement_then_unimplement_is_the_function_again():
    g0   = graph()
    done = Implement({W('body'): 'a description, not a callable'}).apply(g0)
    assert done[W('body')] == implemented(g0[W('body')],
                                                  'a description, not a callable')
    assert Unimplement((W('body'),)).apply(done)[W('body')] == g0[W('body')]


@pytest.mark.parametrize('op, found', [
    (lambda: AssignDriver(W('body'), DriverChoice(Bare)),     [NotAConditionalNode]),
    (lambda: UnassignDriver(W('solve')),                        [NotDriven]),
    (lambda: Implement({W('solve'): print}), [ImplementationWithoutDriver]),
    (lambda: Unimplement((W('body'),)),                  [AttributeNotSet]),
])
def test_each_edit_refuses_the_wrong_node_as_data(op, found):
    '''Refused as data, whether by the op as it is built (its driver) or as it is applied.'''
    assert kinds(raised(lambda: op().apply(graph()))) == found


def test_a_requirement_is_refused_by_the_driver_before_the_graph_is_touched():
    '''What `apply` would raise from the driven node's constructor, `refusals` already says --
    and a node determining nothing is refused by the driver's own `accepts`.'''
    g0 = Graph({W('req'): Holds((r,), ())}, {})
    assert kinds(refusals(AssignDriver(W('req'), DriverChoice(Solo)), g0)) == [NotAccepted]


def test_a_driver_is_not_put_on_twice():
    '''The node's own rule, which the op asks before the graph is touched.'''
    driven = AssignDriver(W('solve'), DriverChoice(Bare)).apply(graph())
    assert kinds(refusals(AssignDriver(W('solve'), DriverChoice(Bare)), driven)) == [DrivenTwice]
    # a driver with reports: the second driver is named, not its reports owned twice
    solo = AssignDriver(W('solve'), DriverChoice(Solo, (Steps,)))
    assert kinds(refusals(solo, solo.apply(graph()))) == [DrivenTwice]
    with pytest.raises(TypeError, match='already carries an algorithm'):
        solo.apply(solo.apply(graph()))
    body = Implement({W('body'): print})
    assert kinds(refusals(body, body.apply(graph()))) == [AttributeAlreadySet]


# ---------------------------------------------------------------- what runs a driver

def test_a_driven_node_is_implemented_like_a_function():
    '''One op at both levels: a body on a function, what runs the driver on a driven
    node -- and `Unimplement` takes either off.'''
    driven = AssignDriver(W('solve'), DriverChoice(Solo, (Steps,))).apply(graph())
    done   = Implement({W('solve'): print}).apply(driven)
    node   = done[W('solve')]
    assert node == implemented(driven[W('solve')], print)
    assert node.driver is not None and is_implemented(node)
    assert (node.reads, node.owns, node.owns_inside) == (driven[W('solve')].reads,
                                                      driven[W('solve')].owns, (u,))
    assert Unimplement((W('solve'),)).apply(done)[W('solve')] == driven[W('solve')]


def test_the_outer_layer_comes_off_first():
    '''An implemented driven node is not driven again, implemented again or redetermined:
    each would change what the implementation was chosen for. Undriving it is the driven
    layer's op, which cannot ask the implemented layer's rule: the node it leaves is refused
    where that rule is asked, by an implemented graph.'''
    driven = AssignDriver(W('solve'), DriverChoice(Bare)).apply(graph())
    done   = Implement({W('solve'): print}).apply(driven)
    again  = Implement({W('solve'): print})
    undriven = UnassignDriver(W('solve')).apply(done)
    assert ImplementationWithoutDriver in kinds(Implemented.check(undriven))
    assert kinds(refusals(AssignDriver(W('solve'), DriverChoice(Bare)), done)) == [DrivenTwice]
    assert kinds(refusals(again, done))                              == [AttributeAlreadySet]
    assert kinds(refusals(Undetermine(W('solve')), done)) == [OwnsInsideDriven]


def test_an_implementation_goes_on_a_function_or_a_driven_node():
    '''A bare condition node is refused one: nothing says what would run it until a driver
    is on. The implemented layer's rule, asked by `Implement` before the graph is touched and by
    an implemented graph; built by hand, the node exists until then.'''
    bare = implemented(Holds((r,), (u,)), print)
    assert kinds(check_implementation_fits.node(W('solve'), bare)) == [ImplementationWithoutDriver]
    assert kinds(refusals(Implement({W('solve'): print}), graph())) == [ImplementationWithoutDriver]
    with pytest.raises(TypeError, match='Implementation does not fit a ConditionalNode'):
        Implement({W('solve'): print}).apply(graph())


def test_a_driver_goes_on_a_node_carrying_attributes():
    '''The driver is the node's own field, so what the node carries stays where asking
    the graph's node finds it. (A fold of such a node is refused: `test_combine`.)'''
    class Note: ...
    noted = with_driver(dataclasses.replace(Holds((r,), (u,)), attributes=OrderedMap({Note: 'n'})), Bare, NONE)
    assert noted.attributes == OrderedMap({Note: 'n'}) and noted.driver is not None


def test_an_implemented_driven_node_keeps_what_runs_it_through_a_rename():
    '''`Holds.relabel` builds a fresh node and never mentions what it carries:
    `relabel` puts the driver and the attributes back, and the implementation holds, the
    family being the same.'''
    driven = AssignDriver(W('solve'), DriverChoice(Solo, (Steps,))).apply(graph())
    done   = Implement({W('solve'): print}).apply(driven)
    moved  = Rename(W('solve'), ((W('^start.u'), g),)).apply(done)[W('solve')]
    assert is_implemented(moved) and moved.driver.data[Start] == (g,)


def test_one_op_implements_several_nodes_and_takes_them_off():
    '''A backend chosen is one decision: one op, one rebuild.'''
    driven = AssignDriver(W('solve'), DriverChoice(Solo, (Steps,))).apply(graph())
    done   = Implement({W('body'): len, W('solve'): print}).apply(driven)
    assert (implementation_of(done[W('body')]), implementation_of(done[W('solve')])) == (len, print)
    assert Unimplement((W('body'), W('solve'))).apply(done) == driven


def test_an_op_naming_nothing_is_refused():
    assert kinds(violations(Implement, OrderedMap())) == [NoAttributeNamed]
    assert kinds(violations(Unimplement, ())) == [NoAttributeNamed]


# ---------------------------------------------------------------- the proofs

def test_driven_then_implemented():
    '''A driver on every problem, then what runs every node -- each level refusing
    what it adds, by kind, and nothing a backend asks.'''
    g0     = graph()
    driven = AssignDriver(W('solve'), DriverChoice(Solo, (Steps,))).apply(g0)
    done   = Implement({W('body'): len, W('solve'): print}).apply(driven)
    assert kinds(Driven.check(g0)) == [Undriven]
    assert kinds(Implemented.check(driven)) == [NoImplementation, NoImplementation]
    Implemented.prove(done)
    assert recalled(done, Driven)


def test_assign_by_rule_places_what_is_asked_and_what_it_needs():
    '''Each role names its places, off each unknown or off the problem; `asks` wires a report,
    and a report the family does not list as optional is refused before anything is placed.'''
    driven = AssignDriver(W('solve'), DriverChoice(Solo, (Steps,))).apply(graph())[W('solve')]
    assert driven.driver.places == placed()
    plain = AssignDriver(W('solve'), DriverChoice(Solo)).apply(graph())[W('solve')]
    assert plain.driver.reports == by_role() and plain.driver.places == placed(steps=False)
    assert kinds(raised(DriverChoice, Solo, (History,))) == [NotNamed]
