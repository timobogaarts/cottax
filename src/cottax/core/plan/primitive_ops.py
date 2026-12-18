'''
The plan's primitive ops, one per field of an `Edit`: `Insert`, `Delete`, `Replace`, `Nest`,
`Unnest`. A primitive is any op that is one `Edit`, decided once off the graph; one change is one
`Edit` (lineage reads edits), so an op removing and rebuilding in place is a primitive too
(`Contract`, `Combine`). Ops made of several changes are composites (`composite_ops.py`).
'''

from collections.abc import Collection, Iterator

from ..maths.definition import NodeDefinition
from ..frozen import OrderedMap, Violation, converted, as_ordered_map
from ..maths.graph import Graph, NotBound
from ..maths.places import Label, Place
from .op import PrimitiveOp
from .places import Relation
from .edit import Edit


def nested_among[N: Label](graph: Graph[N, Place], names: Collection[N]) -> frozenset[N]:
    '''The inners of the pairs with both ends in `names`: what removing them all unnests.'''
    return frozenset(i for i, o in graph.within.items() if i in names and o in names)


def stranded[N: Label](graph: Graph[N, Place], removed: Collection[N]) -> Iterator[Violation]:
    '''A nesting pair losing exactly one end to `removed`. A nesting is a decision the plan
    recorded, so it is not dropped silently: `Unnest` first. Losing both ends is fine.'''
    if broken := [(i, o) for i, o in graph.within.items() if (i in removed) != (o in removed)]:
        yield Stranded(tuple(i for i, _ in broken), tuple(o for _, o in broken))
# ---------------------------------------------------------------- the bindings

class Insert[N: Label, V: Place](PrimitiveOp[N, V]):
    '''Add nodes to the graph (Edit refuses already present name)'''
    nodes : OrderedMap[N, NodeDefinition[V]] = converted(as_ordered_map)
    def _edit(self, graph: Graph[N, V]) -> Edit[N, V]:
        return Edit(insert=self.nodes)
    def _places(self, graph: Graph[N, V]) -> dict[V, Relation[V]]:  return {}
    def _fresh(self, graph: Graph[N, V]) -> frozenset[V]:
        '''The places its nodes name that the graph neither names nor holds an entry for:
        made from nothing.'''
        known = {*graph.variables, *graph.places}
        return frozenset(v for d in self.nodes.values() for v in (*d.reads, *d.owns) if v not in known)
    def __repr__(self) -> str:  
        return f'insert({", ".join(str(n) for n in self.nodes)})'
    
def check_strands_no_pair(op: 'Delete', graph: Graph) -> Iterator[Violation]:
    '''No nesting pair loses one end and keeps the other.'''
    yield from stranded(graph, set(op.nodes))


class Delete[N: Label](PrimitiveOp[N, Place]):
    '''Remove nodes. A pair with both nodes deleted removes the nesting; one losing one end
    is refused (`Stranded`): `Unnest` it first.'''
    nodes : tuple[N, ...]
    checks_graph = (check_strands_no_pair,)
    def _edit(self, graph: Graph[N, Place]) -> Edit[N, Place]:
        '''A pair losing both ends goes with them.'''
        gone = frozenset(self.nodes)
        return Edit(unnest=nested_among(graph, gone), remove=gone)
    def _places(self, graph: Graph[N, Place]) -> dict[Place, Relation[Place]]:  return {}
    def _fresh(self, graph: Graph[N, Place]) -> frozenset[Place]:             return frozenset()
    def __repr__(self) -> str:
        return f'delete({", ".join(str(n) for n in self.nodes)})'
# ---------------------------------------------------------------- the nesting

def check_ends_bound(op: 'Nest', graph: Graph) -> Iterator[Violation]:
    '''Both ends of the pair are nodes of the graph.'''
    for n in dict.fromkeys((op.inner, op.outer)):
        if n not in graph:
            yield NotBound(n)


class Nest[N: Label](PrimitiveOp[N, Place]):
    '''Record that one problem is answered inside another's iteration. A loop the pair
    would close is `Valid`'s to refuse, where it is kept.'''
    inner : N
    outer : N
    checks_graph = (check_ends_bound,)
    def _edit(self, graph: Graph[N, Place]) -> Edit[N, Place]:
        return Edit(nest={self.inner: self.outer})
    def _places(self, graph: Graph[N, Place]) -> dict[Place, Relation[Place]]:  return {}
    def _fresh(self, graph: Graph[N, Place]) -> frozenset[Place]:             return frozenset()
    def __repr__(self) -> str:
        return f'nest({self.inner} in {self.outer})'

class Unnest[N: Label](PrimitiveOp[N, Place]):
    '''The inverse of `Nest`.'''
    inner : N
    def _edit(self, graph: Graph[N, Place]) -> Edit[N, Place]:
        return Edit(unnest=frozenset({self.inner}))
    def _places(self, graph: Graph[N, Place]) -> dict[Place, Relation[Place]]:  return {}
    def _fresh(self, graph: Graph[N, Place]) -> frozenset[Place]:             return frozenset()
    def __repr__(self) -> str:
        return f'unnest({self.inner})'

# ---------------------------------------------------------------- a definition replaced
def check_made_mentioned(op: 'Replace') -> Iterator[Violation]:
    '''Each place `made` states is one a new definition holds.'''
    held = {v for node in op.nodes.values() for v in (*node.reads, *node.owns)}
    if stray := tuple(p for p in op.made if p not in held):
        yield MadeNotHeld(stray)

class Replace[N: Label, V: Place](PrimitiveOp[N, V]):
    '''Redefine nodes in place (Edit refuses a name not bound). A place the new definitions
    introduce is stated in `made`: made from a place for a purpose (`Derived`), wired onto one
    (`Wired`), or `None` for made from nothing. One not stated is unaccounted for.'''
    nodes : OrderedMap[N, NodeDefinition[V]] = converted(as_ordered_map)
    made  : OrderedMap[V, Relation[V] | None] = converted(as_ordered_map, default={}, kw_only=True)
    checks = (check_made_mentioned,)
    def _edit(self, graph: Graph[N, V]) -> Edit[N, V]:
        return Edit(redefine=self.nodes)
    def _places(self, graph: Graph[N, V]) -> dict[V, Relation[V]]:
        return {p: r for p, r in self.made.items() if r is not None}
    def _fresh(self, graph: Graph[N, V]) -> frozenset[V]:
        return frozenset(p for p, r in self.made.items() if r is None)
    def __repr__(self) -> str:
        return f'replace({", ".join(str(n) for n in self.nodes)})'


# ----------------------------------------------------------------- violation finals

class MadeNotHeld(Violation):
    places : tuple
    error    = ValueError
    template = ('{places!r} are stated made, but no new definition holds them: a `Replace` '
                'states only the places it introduces')


class Stranded(Violation):
    inner : tuple[Label, ...]
    outer : tuple[Label, ...]
    error    = ValueError
    template = ('{inner} in {outer} would lose one end and keep the other -- `Unnest` it first, '
                 'so a plan never quietly voids what an earlier op recorded')
