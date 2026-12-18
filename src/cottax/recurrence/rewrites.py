'''`AddDoE` and `AddRecurrence`: a DoE, or a loop carrying states, put around the part of a graph
between the places it gives and the places it reads back.'''

from collections.abc import Iterable, Iterator

from ..core import (
    Composite, ConditionalNode, Dependencies, Graph, GraphOp, Initial, Insert, Label, Mint, Nest, Place, Valid,
    Violation, enclosers,
)
from ..core.frozen import OrderedMap, as_ordered_map, converted
from ..core.plan.places import Derived
from .mints import All, Final
from .recurrence_condition import Carried, Collected, RecurrenceCondition, Swept


def check_swept_are_read(op: 'AddDoE | AddRecurrence', graph: Graph) -> Iterator[Violation]:
    '''Each place swept is one a node reads. That no other node computes it is the graph's to
    refuse (`OwnedTwice`), where it is kept.'''
    if unread := tuple(p for p in op.over if p not in graph.readers):
        yield SweepsUnread(unread)


def check_collected_are_computed(op: 'AddDoE | AddRecurrence', graph: Graph) -> Iterator[Violation]:
    '''Each place collected is one a node computes.'''
    if missing := tuple(p for p in op.collect if p not in graph.owners):
        yield CollectsUncomputed(missing)


def check_carried_are_read(op: 'AddRecurrence', graph: Graph) -> Iterator[Violation]:
    '''Each state carried is one a node reads.'''
    if unread := tuple(p for p in op.carry if p not in graph.readers):
        yield CarriesUnread(unread)


def check_carried_are_computed(op: 'AddRecurrence', graph: Graph) -> Iterator[Violation]:
    '''What each state is carried on as is a place a node computes.'''
    if missing := tuple(dict.fromkeys(p for p in op.carry.values() if p not in graph.owners)):
        yield CarriesUncomputed(missing)


def _around[N: Label, V: Place](graph: Graph[N, V], at: N, condition: RecurrenceCondition[V],
                                named: Iterable[tuple[Mint, V]]) -> tuple[GraphOp[N, V], ...]:
    '''The node holding `condition` bound at `at`, its places outside derived as `named` says
    (a table a node already names is as it is), and the enclosers it goes around nested in it:
    those depending on what it gives that what it reads back depends on, so on its cycle and not
    only through its results.'''
    known  = {*graph.variables, *graph.places}
    made   = {mint(p): Derived(p, mint) for mint, p in named if mint(p) not in known}
    deps   = Dependencies.of(graph)
    before = set(deps.ancestors(deps.owner[p] for p in condition.reads_inside))
    after  = set(deps.reach(condition.owns_inside))
    return (Insert({at: ConditionalNode(condition)}, made=made),
            *(Nest(p, at) for p in enclosers(graph.definitions)
              if p in before and p in after and p not in graph.within))


class AddDoE[N: Label, V: Place](Composite[N, V]):
    '''
    Run graph over `over`, collecting the results of `collect` and places the node at `at`.
    '''

    at      : N
    over    : tuple[V, ...]
    collect : tuple[V, ...] = ()
    collect_outputs : bool = False
    '''Also collect each output of the graph (read by no node) that depends on what is swept.
    
    Otherwise, a node that reads an output of this subgraph but itself is not on the subgraph needs to be explicitly
    collected (or would fail executability since it's not on this cycle with OutsideReadsInside)
    '''

    needs = Valid
    checks_graph = (check_swept_are_read, check_collected_are_computed)

    def _ops(self, graph: Graph[N, V]) -> tuple[GraphOp[N, V], ...]:
        collect = self._collected(graph)
        every   = All()
        return _around(graph, self.at,
                       RecurrenceCondition(tuple(Swept(p, every(p)) for p in self.over),
                                           tuple(Collected(p, every(p)) for p in collect)),
                       ((every, p) for p in (*self.over, *collect)))

    def _collected(self, graph: Graph[N, V]) -> tuple[V, ...]:
        '''Additional collections of graph outputs. '''
        if not self.collect_outputs:
            return self.collect
        deps  = Dependencies.of(graph)
        after = set(deps.reach(self.over))
        return (*self.collect, *(p for p in graph.boundary_outputs
                                 if deps.owner[p] in after and p not in self.collect))

    def __repr__(self) -> str:
        collect = (*map(str, self.collect), *(('outputs',) if self.collect_outputs else ()))
        return (f'doe({self.at}: {", ".join(collect)} over '
                f'{", ".join(map(str, self.over))})')


class AddRecurrence[N: Label, V: Place](Composite[N, V]):
    '''
    Run the graph step after step, each step's `carry` values given to the next.

    A state `x` starts from `^initial.x` and its last value is `^final.x`; what is swept and
    collected is at `^all.w` and `^all.y`, as for `AddDoE`. Solves between are nested. A
    solve's start is a state like any other, once the solve has its driver: add the loop after.

    Args:
        at: the node name the recurrence is bound at.
        carry: per state, a place read and computed by no node, the place computed that it is
            at the next step.
        over: the places given a row of their table per step.
        collect: the places computed whose value at every step is kept; for a state's history,
            what it is carried on as.
        steps: how many steps, where `over` is empty.
    '''

    at      : N
    carry   : OrderedMap[V, V] = converted(as_ordered_map)
    over    : tuple[V, ...] = ()
    collect : tuple[V, ...] = ()
    steps   : int | None = None

    needs = Valid
    checks_graph = (check_carried_are_read, check_carried_are_computed,
                    check_swept_are_read, check_collected_are_computed)

    def _ops(self, graph: Graph[N, V]) -> tuple[GraphOp[N, V], ...]:
        every, initial, final = All(), Initial(), Final()
        return _around(graph, self.at,
                       RecurrenceCondition(tuple(Swept(p, every(p)) for p in self.over),
                                           tuple(Collected(p, every(p)) for p in self.collect),
                                           tuple(Carried(x, to, initial(x), final(x))
                                                 for x, to in self.carry.items()),
                                           self.steps),
                       (*((mint, x) for x in self.carry for mint in (initial, final)),
                        *((every, p) for p in (*self.over, *self.collect))))

    def __repr__(self) -> str:
        parts = (', '.join(f'{x} <- {to}' for x, to in self.carry.items()),
                 *((f'collecting {", ".join(map(str, self.collect))}',) if self.collect else ()),
                 f'over {", ".join(map(str, self.over))}' if self.over else f'{self.steps} steps')
        return f'recurrence({self.at}: {"; ".join(parts)})'


# ----------------------------------------------------------------- violation finals

class SweepsUnread(Violation):
    places : tuple[Place, ...]
    error    = ValueError
    template = '{places!r} are read by no node, so sweeping them changes nothing'


class CollectsUncomputed(Violation):
    places : tuple[Place, ...]
    error    = ValueError
    template = '{places!r} are computed by no node, so there is nothing to collect per sample'


class CarriesUnread(Violation):
    places : tuple[Place, ...]
    error    = ValueError
    template = ('{places!r} are read by no node, so carrying them changes nothing; a solve\'s start '
                'is read once it has its driver, so add the recurrence after driving it')


class CarriesUncomputed(Violation):
    places : tuple[Place, ...]
    error    = ValueError
    template = ('{places!r} are computed by no node, so there is nothing to carry to the next step; '
                'to carry a state on as it is, compute it with a function returning it')
