'''
The edits putting a driver on, converting it to another family, and taking it off.
'''

import dataclasses
from collections.abc import Callable, Collection, Iterator, Mapping

from ..frozen import OrderedMap, Violation, violations
from ..maths import Label, Graph, Place
from ..plan import Composite, Edit, PrimitiveOp
from .condition import Condition
from .driver import Driver, DriverFamily, NotNamed, Role
from .node import ConditionalNode, is_driven

type ByRole[V] = Mapping[type[Role], tuple[V, ...]]
'''Per role, its places.'''


def driven(node: ConditionalNode | Condition, family: type[DriverFamily],
           places: ByRole = OrderedMap()) -> ConditionalNode:
    '''`node` answered by `family`, its roles at `places`: how a node is built driven,
    outside a plan. A condition is taken as the node holding it. Held in the family's order
    (`roles`), whatever order it is written in, so two equal choices make equal nodes.
    Refused as `Assign` refuses it: a second driver, roles not of one choice, one not
    fitting.'''
    node = node if isinstance(node, ConditionalNode) else ConditionalNode(node)
    if is_driven(node):
        raise DrivenTwice(node, family.__name__).raised
    return dataclasses.replace(node, driver=Driver(family, in_order(family, places)))


def in_order[V](family: type[DriverFamily], by: ByRole[V]) -> OrderedMap[type[Role], tuple[V, ...]]:
    '''`by` in the order `family` names its roles; a role it does not name last, as written,
    for the driver's own rule to refuse.'''
    order = {r: i for i, r in enumerate(family.roles())}
    return OrderedMap(sorted(OrderedMap(by).items(), key=lambda kv: order.get(kv[0], len(order))))


def driving_violations(node: ConditionalNode, family: type[DriverFamily],
                       places: ByRole = OrderedMap()) -> Iterator[Violation]:
    '''Every rule `driven(node, family, places)` breaks, as data: a second driver first,
    since its reports would otherwise read as owned twice; then the driver's own rules; then
    the node's, its driver fitting the condition among them.'''
    if is_driven(node):
        yield DrivenTwice(node, family.__name__)
        return
    places = in_order(family, places)
    if found := list(violations(Driver, family, places)):
        yield from found
        return
    yield from violations(ConditionalNode, node.condition, driver=Driver(family, places),
                          attributes=node.attributes)


def check_a_condition_node(op: 'Assign | AssignByRule', graph: Graph) -> Iterator[Violation]:
    '''A condition node to drive -- and, for `AssignByRule`, to read before its places are
    made from it.'''
    if not isinstance(node := graph[op.problem], ConditionalNode):
        yield NotAConditionalNode(op.problem, type(node).__name__)


def check_drivable(op: 'Assign', graph: Graph) -> Iterator[Violation]:
    '''An algorithm goes on a condition node without one, and the node it makes is well
    formed -- asked here, so a refusal is data before the graph is touched.'''
    if isinstance(node := graph[op.problem], ConditionalNode):
        yield from driving_violations(node, op.family, op.places)


class Assign[N: Label, V: Place](PrimitiveOp[N, V]):
    '''Attach a driver to a condition node, and say where each of its roles sits: the
    algorithm choice and its places, recorded in the plan and carried by the node. Where a
    place sits is a decision, so the op records it: a surface supplies the obvious ones.'''

    problem : N
    family  : type[DriverFamily]
    places  : OrderedMap[type[Role], tuple[V, ...]] = OrderedMap()

    checks_graph = (check_a_condition_node, check_drivable)

    def _edit(self, graph: Graph[N, V]) -> Edit[N, V]:
        return Edit(redefine=OrderedMap(
            {self.problem: driven(graph[self.problem], self.family, self.places)}))

    def __repr__(self) -> str:
        return f'assign({self.problem} <- {self.family.__name__})'


def check_optional_listed(op: 'AssignByRule') -> Iterator[Violation]:
    '''Each role asked is one the family lists as optional: a report, or data. What a report
    needs comes with it, never asked alone.'''
    if extra := tuple(r.__name__ for r in op.optional_chosen if r not in op.family.optional):
        yield NotNamed(repr(op), extra)


def assigned_by_rule[N: Label, V: Place](graph: Graph[N, V], problem: N, family: type[DriverFamily],
                                         places: Callable[..., tuple[V, ...]],
                                         optional_chosen: Collection[type[Role]] = ()) -> 'Assign[N, V]':
    '''The `Assign` an `AssignByRule` makes on `graph`: each role at the place the rule
    gives it, read off the condition as it now is.'''
    condition = graph[problem].condition
    return Assign(problem, family, OrderedMap(
        (r, places(problem, condition, r)) for r in family.roles_for(optional_chosen)))


class AssignByRule[N: Label, V: Place](Composite[N, V]):
    '''`Assign` at the places `places(problem, condition, role)` gives each role: what the
    family requires, the roles `optional_chosen` names, and what those need. The condition is read when it
    is applied: the rule is recorded, so a changed model has its places derived again.'''

    problem : N
    family  : type[DriverFamily]
    places  : Callable[..., tuple[V, ...]]
    optional_chosen : Collection[type[Role]] = ()
    '''The optional roles wired: reports asked for, and optional data given.'''

    checks = (check_optional_listed,)
    checks_graph = (check_a_condition_node,)

    def _ops(self, graph: Graph[N, V]) -> tuple[Assign[N, V]]:
        return (assigned_by_rule(graph, self.problem, self.family, self.places, self.optional_chosen),)

    def __repr__(self) -> str:
        return f'assign({self.problem} <- {self.family.__name__}, at its default places)'


def check_undrives_a_driven_node(op: 'Undrive', graph: Graph) -> Iterator[Violation]:
    '''There is an algorithm to drop. What the node carries is not asked here: whether it
    fits a node without a driver is its own layer's rule (an implementation's is
    `realisation`'s, asked where that is proved).'''
    if not is_driven(node := graph[op.problem]):
        yield NotDriven(op.problem, type(node).__name__)


class Undrive[N: Label, V: Place](PrimitiveOp[N, V]):
    '''The inverse of `Assign`: the condition node alone again, and the driver's places
    gone with it. What the node carries stays on it: what runs the driver no longer fits, so
    `Unimplement` it first, or a realised graph refuses it (`ImplementationWithoutDriver`).'''

    problem : N

    checks_graph = (check_undrives_a_driven_node,)

    def _edit(self, graph: Graph[N, V]) -> Edit[N, V]:
        return Edit(redefine=OrderedMap({self.problem: dataclasses.replace(graph[self.problem], driver=None)}))

    def __repr__(self) -> str:
        return f'undrive({self.problem})'


def reassigned(op: 'Reassign', driver: Driver) -> OrderedMap:
    '''The places a `Reassign` keeps: every role held but those it drops.'''
    return OrderedMap((r, ps) for r, ps in driver.places.items() if r not in op.drop)


def check_reassignable(op: 'Reassign', graph: Graph) -> Iterator[Violation]:
    '''A driven node, each role it holds kept by the new family or dropped by name, and the
    node it makes well formed -- the new family accepting it, its roles one choice.'''
    if not is_driven(node := graph[op.problem]):
        yield NotDriven(op.problem, type(node).__name__)
        return
    kept = reassigned(op, node.driver)
    if lost := tuple(r.__name__ for r in kept if r not in op.family.roles()):
        yield RoleDropped(op.problem, op.family.__name__, lost)
        return
    yield from driving_violations(dataclasses.replace(node, driver=None), op.family, kept)


class Reassign[N: Label, V: Place](PrimitiveOp[N, V]):
    '''The node answered by another family instead, each role it holds kept at its places (a
    `Start` stays where it was): converting, say, a fixed-point iteration to root finding is
    a stated choice, never a fallback. A role the new family does not name is refused unless
    `drop` names it; a role it requires and the node does not hold is refused too. What runs
    the old driver stays on the node, as for `Undrive`.'''

    problem : N
    family  : type[DriverFamily]
    drop    : tuple[type[Role], ...] = ()

    checks_graph = (check_reassignable,)

    def _edit(self, graph: Graph[N, V]) -> Edit[N, V]:
        node = graph[self.problem]
        return Edit(redefine=OrderedMap({self.problem: dataclasses.replace(
            node, driver=Driver(self.family, in_order(self.family, reassigned(self, node.driver))))}))

    def __repr__(self) -> str:
        return f'reassign({self.problem} <- {self.family.__name__})'


# ----------------------------------------------------------------- violation finals


class RoleDropped(Violation):
    problem : object
    family  : str
    roles   : tuple
    error    = ValueError
    template = ('{problem!r} holds {roles!r}, which {family} does not name: `drop` them by name '
                'to reassign it')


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
