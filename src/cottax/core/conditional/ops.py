'''
The ops on a condition node: its driver put on (`Assign`, `AssignByRule`) and taken off
(`Undrive`), and what it owns inside (`SetOwnsInside`) -- a choice for a condition that
stores it, which `relational.Determine` / `Undetermine` say in their words.
'''

import dataclasses
from collections.abc import Iterator

from ..frozen import OrderedMap, Violation, answer, as_ordered_map, converted, dotted
from ..frozen.answer import Unanswered
from ..maths import Label, Graph, Place, PlaceOfNode
from ..plan import Composite, Edit, GraphOp, PrimitiveOp, Replace
from ..plan.places import Derived, Relation
from .condition import ChoosesUnknowns
from .driver import ConditionItself, Driver, DriverChoice, DriverFamily
from .node import ConditionalNode


# ---------------------------------------------------------------- the driver

def check_a_condition_node(op: 'Assign | AssignByRule', graph: Graph) -> Iterator[Violation]:
    '''A condition node to drive.'''
    if not isinstance(node := graph[op.problem], ConditionalNode):
        yield NotAConditionalNode(op.problem, type(node).__name__)

def check_not_driven(op: 'Assign | AssignByRule', graph: Graph) -> Iterator[Violation]:
    '''No driver on it yet.'''
    if isinstance(node := graph[op.problem], ConditionalNode) and node.driver is not None:
        yield DrivenTwice(op.problem, op.family.__name__)

class Assign[N: Label, V: Place](PrimitiveOp[N, V]):
    '''Attach a driver to a condition node, at the places given for its roles.

    The driver checks its places fit its family; the node, that they fit its condition.
    Where each place it makes comes from is `made`'s to say: per place, the place it is made
    from and for what (`Derived`), or `None` for one made from nothing. A new place `made`
    does not name is unaccounted for, and refused (`FactsUnaccounted`).
    '''

    problem : N
    driver  : Driver[V]
    made    : OrderedMap[V, Derived[V] | None] = converted(as_ordered_map, default={}, kw_only=True)

    checks_graph = (check_a_condition_node, check_not_driven)

    @property
    def family(self) -> type[DriverFamily]:
        return self.driver.family

    def _edit(self, graph: Graph[N, V]) -> Edit[N, V]:
        return Edit(redefine={self.problem: dataclasses.replace(graph[self.problem], driver=self.driver)})

    def _places(self, graph: Graph[N, V]) -> dict[V, Relation[V]]:
        return {p: d for p, d in self.made.items() if d is not None}

    def _fresh(self, graph: Graph[N, V]) -> frozenset[V]:
        return frozenset(p for p, d in self.made.items() if d is None)

    def __repr__(self) -> str:
        return f'assign({self.problem} <- {self.driver.family.__name__})'

def check_subjects_placeable(op: 'AssignByRule', graph: Graph) -> Iterator[Violation]:
    '''Each place a chosen role has stands for an unknown, or for the problem as a whole,
    whose place the node name's class gives (`PlaceOfNode`).'''
    if not isinstance(node := graph[op.problem], ConditionalNode):
        return
    condition = node.condition
    for role in op.choice.roles:
        for subject in role.index(condition):
            if subject is ConditionItself:
                if answer(PlaceOfNode, op.problem, None) is None:
                    yield Unanswered(PlaceOfNode.__qualname__, dotted(type(op.problem)))
                    return
            elif subject not in condition.owns_inside:
                yield SubjectUnplaced(role.__name__, subject)

class AssignByRule[N: Label, V: Place](PrimitiveOp[N, V]):
    '''`Assign` with the roles chosen, each place named by its role: `Start()(u)` for an
    unknown `u`, made from `u` for that role; `Steps()(<the problem's place>)` for the
    problem as a whole, made from nothing. A place put elsewhere is a `Rename` after.'''

    problem : N
    choice  : DriverChoice

    checks_graph = (check_a_condition_node, check_not_driven, check_subjects_placeable)

    @property
    def family(self) -> type[DriverFamily]:
        return self.choice.family

    def _placed(self, graph: Graph[N, V]) -> tuple[tuple[type, V, Derived[V] | None], ...]:
        '''Per role chosen, each of its places, with what it is made from (`None`: nothing).'''
        condition, out = graph[self.problem].condition, []
        for role in self.choice.roles:
            mint = role()
            for subject in role.index(condition):
                if subject is ConditionItself:
                    out.append((role, mint(answer(PlaceOfNode, self.problem).place_of(self.problem)), None))
                else:
                    out.append((role, mint(subject), Derived(subject, mint)))
        return tuple(out)

    def _edit(self, graph: Graph[N, V]) -> Edit[N, V]:
        places = {}
        for role, place, _ in self._placed(graph):
            places.setdefault(role, []).append(place)
        driver = Driver(self.choice.family, {r: tuple(ps) for r, ps in places.items()})
        return Edit(redefine={self.problem: dataclasses.replace(graph[self.problem], driver=driver)})

    def _places(self, graph: Graph[N, V]) -> dict[V, Relation[V]]:
        return {p: d for _, p, d in self._placed(graph) if d is not None}

    def _fresh(self, graph: Graph[N, V]) -> frozenset[V]:
        return frozenset(p for _, p, d in self._placed(graph) if d is None)

    def __repr__(self) -> str:
        return f'assign({self.problem} <- {self.choice!r}, at its default places)'

def _driver_of(node: object) -> Driver | None:
    '''The driver `node` carries: `None` for a condition node without one, or another kind.'''
    return node.driver if isinstance(node, ConditionalNode) else None

def check_undrives_a_driven_node(op: 'Undrive', graph: Graph) -> Iterator[Violation]:    
    if _driver_of(node := graph[op.problem]) is None:
        yield NotDriven(op.problem, type(node).__name__)

class Undrive[N: Label, V: Place](Composite[N, V]):
    '''The inverse of `Assign`'''

    problem : N

    checks_graph = (check_undrives_a_driven_node,)

    def _ops(self, graph: Graph[N, V]) -> tuple[GraphOp[N, V], ...]:
        return (Replace({self.problem: dataclasses.replace(graph[self.problem], driver=None)}),)

    def __repr__(self) -> str:
        return f'undrive({self.problem})'


# ---------------------------------------------------------------- what is owned inside

def chooses_unknowns(node: object) -> bool:    
    return isinstance(node, ConditionalNode) and isinstance(node.condition, ChoosesUnknowns)

def check_unknowns_settable(op: 'SetOwnsInside', graph: Graph) -> Iterator[Violation]:
    """The node's condition chooses its unknowns, and the node carries no driver."""
    if not chooses_unknowns(node := graph[op.node]):
        kind = node.condition if isinstance(node, ConditionalNode) else node
        yield OwnsInsideNotAChoice(op.node, type(kind).__name__)
    elif node.driver is not None:
        yield OwnsInsideDriven(op.node)

class SetOwnsInside[N: Label, V: Place](Composite[N, V]):
    """A condition node owns `owns_inside` inside, and nothing else of it changes: with
    none it is a requirement, with some an encloser. For a condition that stores
    `owns_inside` as a field."""

    node        : N
    owns_inside : tuple[V, ...]

    checks_graph = (check_unknowns_settable,)

    def _ops(self, graph: Graph[N, V]) -> tuple[GraphOp[N, V], ...]:
        node = graph[self.node]
        return (Replace({self.node: dataclasses.replace(
            node, condition=node.condition.with_owns_inside(self.owns_inside))}),)

    def __repr__(self) -> str:
        return f'set_owns_inside({self.node} <- {", ".join(str(p) for p in self.owns_inside)})'

# ----------------------------------------------------------------- violation finals

class SubjectUnplaced(Violation):
    role    : str
    subject : object
    error    = TypeError
    template = ('{role} has a place standing for {subject!r}, neither an unknown nor the problem: '
                'pass its places to `Assign`')

class DrivenTwice(Violation):
    problem : object
    driver  : str
    error    = TypeError
    template = ('{problem!r} already carries an algorithm, so a {driver} cannot answer it '
                'too -- `Undrive` it first')


class NotAConditionalNode(Violation):
    problem : object
    kind    : str
    error    = TypeError
    template = ('{problem!r} is a {kind}, not a condition node, so there is nothing for a driver '
                'to answer')


class NotDriven(Violation):
    problem : object
    kind    : str
    error    = TypeError
    template = ('{problem!r} is a {kind} and carries no driver, so there is nothing to '
                'undrive')


class OwnsInsideNotAChoice(Violation):
    node : Label
    kind : str
    error    = TypeError
    template = '{node!r} is a {kind}, and what it owns inside is not a choice'

class OwnsInsideDriven(Violation):
    node : Label
    error    = TypeError
    template = ('{node!r} carries a driver, whose places pair with its unknowns by position: '
                '`Undrive` it, set what it owns inside, and `Assign` again')
