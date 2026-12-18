'''
The ops on a condition node: Assign and Unassign a Driver.
'''

import dataclasses
from collections.abc import Iterator

from ..frozen import Violation, answer, dotted
from ..frozen.answer import Unanswered
from ..maths import Label, Graph, Place, PlaceOfNode
from ..plan import Composite, GraphOp, Replace
from ..plan.places import Derived, Fresh
from .condition import ChoosesUnknowns
from .driver import ConditionItself, Driver, DriverChoice
from .node import ConditionalNode


# ---------------------------------------------------------------- the driver

def check_a_condition_node(op: 'AssignDriver', graph: Graph) -> Iterator[Violation]:
    '''A condition node to drive.'''
    if not isinstance(node := graph[op.problem], ConditionalNode):
        yield NotAConditionalNode(op.problem, type(node).__name__)

def check_not_driven(op: 'AssignDriver', graph: Graph) -> Iterator[Violation]:
    '''No driver on it yet.'''
    if isinstance(node := graph[op.problem], ConditionalNode) and node.driver is not None:
        yield DrivenTwice(op.problem, op.choice.family.__name__)

def check_subjects_placeable(op: 'AssignDriver', graph: Graph) -> Iterator[Violation]:
    '''Each place a chosen role has stands for a place the condition mentions, or for the
    problem as a whole, whose place the node name's class gives (`PlaceOfNode`).'''
    if not isinstance(node := graph[op.problem], ConditionalNode):
        return
    condition = node.condition
    mentioned = {*condition.reads_inside, *condition.owns_inside}
    for role in op.choice.roles:
        for subject in role.index(condition):
            if subject is ConditionItself:
                if answer(PlaceOfNode, op.problem, None) is None:
                    yield Unanswered(PlaceOfNode.__qualname__, dotted(type(op.problem)))
                    return
            elif subject not in mentioned:
                yield SubjectUnplaced(role.__name__, subject)

class AssignDriver[N: Label, V: Place](Composite[N, V]):
    '''Drive a condition node by a DriverChoice.    
    '''

    problem : N
    choice  : DriverChoice

    checks_graph = (check_a_condition_node, check_not_driven, check_subjects_placeable)

    def _ops(self, graph: Graph[N, V]) -> tuple[GraphOp[N, V], ...]:
        node, places, made = graph[self.problem], {}, {}
        for role in self.choice.roles:
            mint, places[role] = role(), ()                     # a role standing for nothing: ()
            for subject in role.index(node.condition):
                if subject is ConditionItself:
                    place = mint(answer(PlaceOfNode, self.problem).place_of(self.problem))
                    made[place] = Fresh()
                else:
                    place = mint(subject)
                    made[place] = Derived(subject, mint)
                places[role] += (place,)
        driver = Driver(self.choice.family, places)
        return (Replace({self.problem: dataclasses.replace(node, driver=driver)}, made=made),)

    def __repr__(self) -> str:
        return f'assign({self.problem} <- {self.choice!r})'

def _driver_of(node: object) -> Driver | None:
    '''The driver `node` carries: `None` for a condition node without one, or another kind.'''
    return node.driver if isinstance(node, ConditionalNode) else None

def check_undrives_a_driven_node(op: 'UnassignDriver', graph: Graph) -> Iterator[Violation]:    
    if _driver_of(node := graph[op.problem]) is None:
        yield NotDriven(op.problem, type(node).__name__)

class UnassignDriver[N: Label, V: Place](Composite[N, V]):
    '''The inverse of `AssignDriver`.'''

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
    """A condition node owns `owns_inside` inside."""

    node        : N
    owns_inside : tuple[V, ...]

    checks_graph = (check_unknowns_settable,)

    def _ops(self, graph: Graph[N, V]) -> tuple[GraphOp[N, V], ...]:
        node, known = graph[self.node], {*graph.variables, *graph.places}
        return (Replace({self.node: dataclasses.replace(
            node, condition=node.condition.with_owns_inside(self.owns_inside))},
            made={u: Fresh() for u in self.owns_inside if u not in known}),)

    def __repr__(self) -> str:
        return f'set_owns_inside({self.node} <- {", ".join(str(p) for p in self.owns_inside)})'

# ----------------------------------------------------------------- violation finals

class SubjectUnplaced(Violation):
    role    : str
    subject : object
    error    = TypeError
    template = ("{role}'s index gives {subject!r}, which is neither a place of the condition "
                'nor the problem: a role names its places only off one of these')

class DrivenTwice(Violation):
    problem : object
    driver  : str
    error    = TypeError
    template = ('{problem!r} already carries an algorithm, so a {driver} cannot answer it '
                'too -- `UnassignDriver` it first')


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
                '`UnassignDriver` it, set what it owns inside, and `AssignDriver` again')
