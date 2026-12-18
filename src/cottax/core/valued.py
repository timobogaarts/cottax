r'''
Values on the graph as a side-table.
'''

from collections.abc import Iterator, Mapping
from dataclasses import replace

from .frozen import OrderedMap, Violation, remembered
from . import Graph, Label, Place, RemovePlaceAttribute, Rules, SetPlaceAttribute, Valid


class Value:
    '''The key of a place's value: what a run is handed there.'''


# ---------------------------------------------------------------- the rules

def check_every_input_valued(graph: Graph) -> Iterator[Violation]:
    '''Every boundary input carries a `Value`.'''
    if missing := tuple(p for p in graph.boundary_inputs if Value not in graph.places.get(p, OrderedMap())):
        yield InputUnvalued(missing)

def check_no_computed_place_valued(graph: Graph) -> Iterator[Violation]:
    '''No place a node computes carries a `Value`: it would never be read.'''
    owned = set(graph.owned_variables)
    if computed := tuple(p for p, a in graph.places.items() if p in owned and Value in a):
        yield ValuedButComputed(computed)


class ValuedInputs(Rules):
    '''What a graph's values say of its places, on their own.'''
    rules = (check_every_input_valued, check_no_computed_place_valued)


class Valued(Valid, ValuedInputs):
    '''A valid graph with a value at exactly its inputs: what `run(graph)` takes.'''


# ---------------------------------------------------------------- giving and taking values

def check_values_on_inputs(op: 'WithValues', graph: Graph) -> Iterator[Violation]:
    '''No place given a value is one a node computes.'''
    owned = set(graph.owned_variables)
    if computed := tuple(p for p in op.values if p in owned):
        yield ValuedButComputed(computed)


class WithValues[N: Label, V: Place](SetPlaceAttribute[N, V]):
    '''Values set on inputs, by place. A place already valued is refused: take it off first
    (`WithoutValues`).'''
    kind = Value
    checks_graph = (check_values_on_inputs,)


class WithoutValues[N: Label, V: Place](RemovePlaceAttribute[N, V]):
    '''The inverse of `WithValues`: the values taken off some places.'''
    kind = Value


def with_values[G: Graph](graph: G, values: Mapping) -> G:
    '''`graph` with `values` set on its inputs, by place (`WithValues`).'''
    return WithValues(values).apply(graph)


def values_of[V: Place](graph: Graph[Label, V]) -> OrderedMap[V, object]:
    '''The values the graph carries at its inputs, in the order of its boundary inputs.'''
    return OrderedMap((p, graph.places[p][Value]) for p in graph.boundary_inputs
                      if Value in graph.places.get(p, OrderedMap()))


@remembered
def without_values[G: Graph](graph: G) -> G:
    '''The graph with every `Value` taken off.'''
    if not any(Value in entry for entry in graph.places.values()):
        return graph                                        # its proofs reused as they are
    stripped = ((p, OrderedMap((k, a) for k, a in entry.items() if k is not Value))
                for p, entry in graph.places.items())
    return replace(graph, places=OrderedMap((p, e) for p, e in stripped if e))


# ----------------------------------------------------------------- violation finals

class InputUnvalued(Violation):
    places : tuple
    error    = KeyError
    template = ('{places!r} are inputs of the graph and carry no value: give each one '
                '(`with_values`)')


class ValuedButComputed(Violation):
    places : tuple
    error    = ValueError
    template = ('{places!r} carry a value but are computed by the graph, so it would never be '
                'read: take it off (`WithoutValues`)')
