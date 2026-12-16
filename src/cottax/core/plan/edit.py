'''
An Edit to a graph: what it changes to an existing graph.

Refused where it does not fit the graph it is applied to, so it is safe on any graph: on the
one its op built it for, or replayed onto another. Replaying an Edit reproduces its effect
exactly (a `redefine` sets the definition its op computed against the graph it met);
re-applying the op reproduces its intent against the graph it now meets. A `Plan` records
and re-applies ops.

These are built by GraphOps (which may make a Edit depend on the graph given) and aren't built by users.
They should use the existing GraphOps, which check what they mean before building one.
'''

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import replace

from ..frozen import Frozen, OrderedMap, Violation, first, converted, as_ordered_map
from ..maths.definition import Attribute, Attributes, NodeDefinition
from ..maths.graph import Graph, NameTaken, NotBound
from ..maths.places import Label, Place

ACCOUNT_FOR_PLACES = False
'''Whether `applied` refuses a new place its Edit says nothing of (`FactsUnaccounted`). Off
until every op making places states them (handoff section 6, phase 1 steps 3 to 5).'''


def as_entries[V: Place](entries: Mapping[V, Mapping[Attribute, object]]
                                  | Iterable[tuple[V, Mapping[Attribute, object]]]
                         ) -> OrderedMap[V, Attributes]:
    '''Each place's whole entry as an `OrderedMap`, an empty one kept: in an Edit it removes.'''
    entries = as_ordered_map(entries)
    if all(isinstance(a, OrderedMap) for a in entries.values()):
        return entries
    return OrderedMap((p, as_ordered_map(a)) for p, a in entries.items())


class Edit[N: Label, V: Place](Frozen):
    '''
    Edit to a graph in the ordering: unnest->(remove, redefine, insert)->nest, with places'
    entries set alongside.

    This ordering ensures a minimal set of Edits for an operation to remain a Valid graph (e.g. a removal Edit would be Unnest only, then remove/redefine/insert Edit instead of a single Edit).    
    '''
    # ------- changes
    unnest   : frozenset[N]                       = frozenset()
    
    remove   : frozenset[N]                       = frozenset()
    redefine : OrderedMap[N, NodeDefinition[V]]   = converted(as_ordered_map, default={})
    insert   : OrderedMap[N, NodeDefinition[V]]   = converted(as_ordered_map, default={})

    nest     : OrderedMap[N, N]                   = converted(as_ordered_map, default={})

    # ------- what places carry
    set_places : OrderedMap[V, Attributes]        = converted(as_entries, default={})
    '''Attributes per place that are set. Not added.'''
    fresh      : frozenset[V]                     = frozenset()
    '''New places (used for checking intent wrt set_places)'''

    def applied[G: Graph[N, V]](self, graph: G) -> G:
        '''Applied to graph; refused where it does not fit it.'''
        first(_misfits(self, graph))
        definitions = OrderedMap({n: self.redefine.get(n, d) for n, d in graph.definitions.items()
                                  if n not in self.remove} | dict(self.insert))
        within = OrderedMap((i, o) for i, o in graph.within.items() if i not in self.unnest)
        places = OrderedMap({p: a for p, a in graph.places.items() if p not in self.set_places}
                            | dict(self.set_places))
        result = replace(graph, definitions=definitions, within=within | self.nest, places=places)
        if ACCOUNT_FOR_PLACES and (self.insert or self.redefine):
            first(unaccounted(self, graph, result))
        return result


def unaccounted(edit: Edit, graph: Graph, result: Graph) -> Iterator[Violation]:
    '''The places `result` names that `graph` neither named nor held an entry for, and `edit`
    neither sets nor states fresh.'''
    known = {*graph.variables, *graph.places, *edit.set_places, *edit.fresh}
    if new := tuple(v for v in result.variables if v not in known):
        yield FactsUnaccounted(new)


def _misfits(edit: Edit, graph: Graph) -> Iterator[Violation]:
    '''
    Where the Edit has no meaning on the graph (e.g. no silent no-ops (for non-empty edits) or inserting already present nodes).
    Does not necessarily leave a Valid graph (see `Plan.keeps` for a way to enforce that)
    '''
    seen, twice = set(), {}
    for n in (*edit.remove, *edit.redefine, *edit.insert):
        if n in seen:
            twice[n] = None
        seen.add(n)
    if twice:
        yield NamedTwice(tuple(twice))
    for n in (*edit.remove, *edit.redefine):
        if n not in graph.definitions:
            yield NotBound(n)
    for n in edit.insert:
        if n in graph.definitions:
            yield NameTaken(n)
    for n in edit.unnest:
        if n not in graph.within:
            yield NotNested(n)
    for n in edit.nest:
        if n in graph.within and n not in edit.unnest:
            yield AlreadyNested(n, graph.within[n])
    if both := tuple(p for p in edit.set_places if p in edit.fresh):
        yield SetAndFresh(both)


# ----------------------------------------------------------------- violation finals

class NotNested(Violation):
    inner : Label
    error    = ValueError
    template = '{inner!r} is not nested inside anything, so there is nothing to undo'

class AlreadyNested(Violation):
    inner : Label
    outer : Label
    error    = ValueError
    template = ('{inner!r} is already answered inside {outer!r} -- a problem has one '
                 'enclosing iteration, so `Unnest` it before nesting it somewhere else')

class NamedTwice(Violation):
    names : tuple[Label, ...]
    error    = ValueError
    template = 'an edit names {names!r} in two of remove / redefine / insert: each says one thing of a name'

class SetAndFresh(Violation):
    places : tuple[Place, ...]
    error    = ValueError
    template = 'an edit both sets and states fresh {places!r}: a place it makes is one or the other'

class FactsUnaccounted(Violation):
    places : tuple[Place, ...]
    error    = ValueError
    template = ('an edit makes the places {places!r} and says nothing of what they carry: '
                'its op states each as derived, wired or fresh')
