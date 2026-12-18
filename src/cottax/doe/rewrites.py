'''`AddDoE`: a DoE put around the part of a graph between the places it sweeps and collects.'''

from collections.abc import Iterator

from ..core import (
    Composite, ConditionalNode, Dependencies, Graph, GraphOp, Insert, Label, Nest, Place, Valid,
    Violation, enclosers,
)
from ..core.plan.places import Derived
from .doe_condition import Collected, DoeCondition, Swept
from .mints import Sampled, Samples


def check_swept_are_read(op: 'AddDoE', graph: Graph) -> Iterator[Violation]:
    '''Each place swept is one a node reads. That no other node computes it is the graph's to
    refuse (`OwnedTwice`), where it is kept.'''
    if unread := tuple(p for p in op.over if p not in graph.readers):
        yield SweepsUnread(unread)


def check_collected_are_computed(op: 'AddDoE', graph: Graph) -> Iterator[Violation]:
    '''Each place collected is one a node computes.'''
    if missing := tuple(p for p in op.collect if p not in graph.owners):
        yield CollectsUncomputed(missing)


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
        samples, sampled = Samples(), Sampled()
        node = ConditionalNode(DoeCondition(tuple(Swept(p, samples(p)) for p in self.over),
                                            tuple(Collected(p, sampled(p)) for p in collect)))
        known = {*graph.variables, *graph.places}       # a table a node already names is as it is
        made  = {mint(p): Derived(p, mint)
                 for mint, places in ((samples, self.over), (sampled, collect))
                 for p in places if mint(p) not in known}
        return (Insert({self.at: node}, made=made),
                *(Nest(p, self.at) for p in self._between(graph, collect) if p not in graph.within))

    def _collected(self, graph: Graph[N, V]) -> tuple[V, ...]:
        '''Additional collections of graph outputs. '''
        if not self.collect_outputs:
            return self.collect
        deps  = Dependencies.of(graph)
        after = set(deps.reach(self.over))
        return (*self.collect, *(p for p in graph.boundary_outputs
                                 if deps.owner[p] in after and p not in self.collect))

    def _between(self, graph: Graph[N, V], collect: tuple[V, ...]) -> tuple[N, ...]:
        '''The enclosers depending on what is swept that what is collected depends on: on the
        DoE's cycle, and not only through its results.'''
        deps   = Dependencies.of(graph)
        before = set(deps.ancestors(deps.owner[p] for p in collect))
        after  = set(deps.reach(self.over))
        return tuple(p for p in enclosers(graph.definitions) if p in before and p in after)

    def __repr__(self) -> str:
        collect = (*map(str, self.collect), *(('outputs',) if self.collect_outputs else ()))
        return (f'doe({self.at}: {", ".join(collect)} over '
                f'{", ".join(map(str, self.over))})')


# ----------------------------------------------------------------- violation finals

class SweepsUnread(Violation):
    places : tuple[Place, ...]
    error    = ValueError
    template = '{places!r} are read by no node, so sweeping them changes nothing'


class CollectsUncomputed(Violation):
    places : tuple[Place, ...]
    error    = ValueError
    template = '{places!r} are computed by no node, so there is nothing to collect per sample'
