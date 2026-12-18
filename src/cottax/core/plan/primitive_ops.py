'''
The plan's primitive ops, one per field of an `Edit`: `Insert`, `Delete`, `Replace`, `Nest`,
`Unnest`, and `SetPlaceAttribute` / `RemovePlaceAttribute` for `set_places`. A primitive is any op that is one `Edit`, decided once off the graph; one change is one
`Edit` (lineage reads edits), so an op removing and rebuilding in place is a primitive too
(`Contract`, `Combine`). Ops made of several changes are composites (`composite_ops.py`).
'''

from collections.abc import Collection, Iterator

from ..maths.definition import Attribute, NodeDefinition
from ..frozen import AbstractClassVar, OrderedMap, Violation, converted, as_ordered_map
from ..maths.graph import Graph, NotBound
from ..maths.places import Label, Place
from .op import PrimitiveOp
from .places import Fresh, Relation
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

def check_made_mentioned(op: 'Insert | Replace') -> Iterator[Violation]:
    '''Each place `made` states is one a new node or definition holds.'''
    held = {v for node in op.nodes.values() for v in (*node.reads, *node.owns)}
    if stray := tuple(p for p in op.made if p not in held):
        yield MadeNotHeld(stray)

class Insert[N: Label, V: Place](PrimitiveOp[N, V]):
    '''Add nodes to the graph (Edit refuses already present name). A place the new nodes
    introduce may be stated in `made`, as for `Replace`; one not stated is `Fresh`.'''
    nodes : OrderedMap[N, NodeDefinition[V]] = converted(as_ordered_map)
    made  : OrderedMap[V, Relation[V]] = converted(as_ordered_map, default={}, kw_only=True)
    checks = (check_made_mentioned,)
    def _edit(self, graph: Graph[N, V]) -> Edit[N, V]:
        return Edit(insert=self.nodes)
    def _places(self, graph: Graph[N, V]) -> dict[V, Relation[V]]:
        '''What `made` states, and `Fresh` for the places its nodes name that the graph neither
        names nor holds an entry for and `made` does not state.'''
        known = {*graph.variables, *graph.places, *self.made}
        unstated = {v: Fresh() for d in self.nodes.values() for v in (*d.reads, *d.owns) if v not in known}
        return {**self.made, **unstated}
    def __repr__(self) -> str:  
        return f'insert({", ".join(str(n) for n in self.nodes)})'
    
def check_strands_no_pair(op: 'Delete', graph: Graph) -> Iterator[Violation]:
    '''No nesting pair loses one end and keeps the other.'''
    yield from stranded(graph, set(op.nodes))


class Delete[N: Label](PrimitiveOp[N, Place]):
    '''Remove nodes. A pair with both nodes deleted removes the nesting; one losing one end
    is refused (`Stranded`): `Unnest` it first. A place no node names afterwards loses its
    attribute entry, as on a `Rename`: a fact left there would come back on the next node naming it.'''
    nodes : tuple[N, ...]
    checks_graph = (check_strands_no_pair,)
    def _edit(self, graph: Graph[N, Place]) -> Edit[N, Place]:
        '''A pair losing both ends goes with them, and so do the entries of places only the
        removed nodes named.'''
        gone = frozenset(self.nodes)
        kept = {v for n in graph.nodes if n not in gone for v in (*graph[n].reads, *graph[n].owns)}
        named = {v for n in gone if n in graph for v in (*graph[n].reads, *graph[n].owns)}
        return Edit(unnest=nested_among(graph, gone), remove=gone,
                    set_places={p: {} for p in graph.places if p in named and p not in kept})
    def _places(self, graph: Graph[N, Place]) -> dict[Place, Relation[Place]]:  return {}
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
    def __repr__(self) -> str:
        return f'nest({self.inner} in {self.outer})'

class Unnest[N: Label](PrimitiveOp[N, Place]):
    '''The inverse of `Nest`.'''
    inner : N
    def _edit(self, graph: Graph[N, Place]) -> Edit[N, Place]:
        return Edit(unnest=frozenset({self.inner}))
    def _places(self, graph: Graph[N, Place]) -> dict[Place, Relation[Place]]:  return {}
    def __repr__(self) -> str:
        return f'unnest({self.inner})'

# ---------------------------------------------------------------- a definition replaced
class Replace[N: Label, V: Place](PrimitiveOp[N, V]):
    '''Redefine nodes in place (Edit refuses a name not bound). A place the new definitions
    introduce is stated in `made`: made from a place for a purpose (`Derived`), wired onto one
    (`Wired`), or made from nothing (`Fresh`). One not stated is unaccounted for.'''
    nodes : OrderedMap[N, NodeDefinition[V]] = converted(as_ordered_map)
    made  : OrderedMap[V, Relation[V]] = converted(as_ordered_map, default={}, kw_only=True)
    checks = (check_made_mentioned,)
    def _edit(self, graph: Graph[N, V]) -> Edit[N, V]:
        return Edit(redefine=self.nodes)
    def _places(self, graph: Graph[N, V]) -> dict[V, Relation[V]]:
        return dict(self.made)
    def __repr__(self) -> str:
        return f'replace({", ".join(str(n) for n in self.nodes)})'


# ---------------------------------------------------------------- what a place carries

def check_names_a_place(op: 'SetPlaceAttribute | RemovePlaceAttribute') -> Iterator[Violation]:
    '''It names at least one place.'''
    if not op.places:
        yield NoPlaceNamed()


def check_places_known(op: 'SetPlaceAttribute | RemovePlaceAttribute', graph: Graph) -> Iterator[Violation]:
    '''Each place is one the graph names or holds an entry for.'''
    known = {*graph.variables, *graph.places}
    if unknown := tuple(p for p in op.places if p not in known):
        yield PlaceUnknown(unknown)


def check_place_settable(op: 'SetPlaceAttribute', graph: Graph) -> Iterator[Violation]:
    '''No place carries one of the kind already.'''
    if carrying := tuple(p for p in op.places if op.kind in graph.places.get(p, OrderedMap())):
        yield PlaceAttributeAlreadySet(carrying, op.kind.__name__)


class SetPlaceAttribute[N: Label, V: Place](PrimitiveOp[N, V]):
    '''Set an attribute of one kind on some places, by place. A subclass names the kind.'''
    kind   : AbstractClassVar[Attribute]
    values : OrderedMap[V, object] = converted(as_ordered_map)
    checks = (check_names_a_place,)
    checks_graph = (check_places_known, check_place_settable)

    @property
    def places(self) -> tuple[V, ...]:
        return tuple(self.values)

    def _edit(self, graph: Graph[N, V]) -> Edit[N, V]:
        return Edit(set_places={p: graph.places.get(p, OrderedMap()) | {self.kind: v}
                                for p, v in self.values.items()})
    def _places(self, graph: Graph[N, V]) -> dict[V, Relation[V]]:  return {}
    def __repr__(self) -> str:
        return (f'{type(self).__name__.lower()}('
                + ', '.join(f'{p} <- {v!r}' for p, v in self.values.items()) + ')')


def check_place_removable(op: 'RemovePlaceAttribute', graph: Graph) -> Iterator[Violation]:
    '''Each place carries one of the kind to take off.'''
    if bare := tuple(p for p in op.places if op.kind not in graph.places.get(p, OrderedMap())):
        yield PlaceAttributeNotSet(bare, op.kind.__name__)


class RemovePlaceAttribute[N: Label, V: Place](PrimitiveOp[N, V]):
    '''The inverse of `SetPlaceAttribute`.'''
    kind   : AbstractClassVar[Attribute]
    places : tuple[V, ...]
    checks = (check_names_a_place,)
    checks_graph = (check_places_known, check_place_removable)

    def _edit(self, graph: Graph[N, V]) -> Edit[N, V]:
        return Edit(set_places={p: OrderedMap((k, a) for k, a in graph.places[p].items() if k is not self.kind)
                                for p in self.places})
    def _places(self, graph: Graph[N, V]) -> dict[V, Relation[V]]:  return {}
    def __repr__(self) -> str:
        return f'{type(self).__name__.lower()}({", ".join(map(str, self.places))})'


# ----------------------------------------------------------------- violation finals

class MadeNotHeld(Violation):
    places : tuple
    error    = ValueError
    template = ('{places!r} are stated made, but no new node or definition holds them: an '
                '`Insert` or `Replace` states only the places it introduces')


class Stranded(Violation):
    inner : tuple[Label, ...]
    outer : tuple[Label, ...]
    error    = ValueError
    template = ('{inner} in {outer} would lose one end and keep the other -- `Unnest` it first, '
                 'so a plan never quietly voids what an earlier op recorded')


class NoPlaceNamed(Violation):
    error    = ValueError
    template = 'names no place, so there is no attribute to set or take off'


class PlaceUnknown(Violation):
    places : tuple
    error    = KeyError
    template = ('{places!r} are neither named by the graph nor hold an entry: an attribute is '
                'set only on a place the graph has')


class PlaceAttributeAlreadySet(Violation):
    places    : tuple
    attribute : str
    error    = TypeError
    template = ('{places!r} already carry a {attribute} -- replacing one with another in silence '
                'is not an edit; take it off first')


class PlaceAttributeNotSet(Violation):
    places    : tuple
    attribute : str
    error    = TypeError
    template = '{places!r} carry no {attribute}, so there is nothing to take off'
