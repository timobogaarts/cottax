'''
The ops on a condition node: its driver put on (`Assign`, `AssignByRule`) and taken off
(`Undrive`), and what it owns inside (`SetOwnsInside`) -- a choice for a condition that
stores it, which `relational.Determine` / `Undetermine` say in their words.
'''

import dataclasses
from collections.abc import Callable, Iterator

from ..frozen import Violation
from ..maths import Label, Graph, Place
from ..plan import Composite, GraphOp, Replace
from .condition import ChoosesUnknowns, Condition
from .driver import Driver, DriverChoice, Role
from .node import ConditionalNode


# ---------------------------------------------------------------- the driver

def check_a_condition_node(op: 'Assign | AssignByRule', graph: Graph) -> Iterator[Violation]:
    '''A condition node to drive.'''
    if not isinstance(node := graph[op.problem], ConditionalNode):
        yield NotAConditionalNode(op.problem, type(node).__name__)

def check_not_driven(op: 'Assign', graph: Graph) -> Iterator[Violation]:
    '''No driver on it yet.'''
    if isinstance(node := graph[op.problem], ConditionalNode) and node.driver is not None:
        yield DrivenTwice(op.problem, op.driver.family.__name__)

class Assign[N: Label, V: Place](Composite[N, V]):
    '''Attach a driver to a condition node, and map its roles to its places.
    
    The driver node itself checks that the places map is valid ()
    '''

    problem : N
    driver  : Driver[V]

    checks_graph = (check_a_condition_node, check_not_driven)

    def _ops(self, graph: Graph[N, V]) -> tuple[GraphOp[N, V], ...]:
        node = graph[self.problem]
        return (Replace({self.problem: dataclasses.replace(node, driver=self.driver)}),)

    def __repr__(self) -> str:
        return f'assign({self.problem} <- {self.driver.family.__name__})'


type PlaceRule[N, V] = Callable[[N, Condition[V], type[Role]], tuple[V, ...]]
'''`(problem, condition, role) -> its places`.'''

class AssignByRule[N: Label, V: Place](Composite[N, V]):
    '''`Assign` with role places through a PlaceRule and roles chosen.    
    '''

    problem    : N
    choice     : DriverChoice
    place_rule : PlaceRule[N, V]

    checks_graph = (check_a_condition_node,)

    def _ops(self, graph: Graph[N, V]) -> tuple[Assign[N, V]]:
        ''''''
        condition = graph[self.problem].condition
        return (Assign(self.problem, Driver(self.choice.family, {
            r: self.place_rule(self.problem, condition, r) for r in self.choice.roles})),)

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
