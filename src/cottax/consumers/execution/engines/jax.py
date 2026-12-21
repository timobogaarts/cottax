'''
A graph, a plan and what a solver is posed, as jax pytrees: registered on importing this. What may
hold arrays is handed to jax, the values a graph carries and each implementation that is a pytree
(an `eqx.Module`, a network); the rest is the static key, compared by value. Under `eqx.filter_jit`
every array is then traced, and anything else is a setting another value of which compiles again.

`Jittable`: a callable graph that, built again, is the same key.
'''

import dataclasses
import functools
import types
from collections.abc import Iterator
from typing import Any

from jax.tree_util import all_leaves, register_pytree_node

from ....core import Graph, Label, NodeDefinition, Place, Plan, Violation, per_node_check
from ....core.frozen import Marker, OrderedMap, remembered
from ....core.implementation import Implementation, ImplementedNodes, implementation_of, is_implemented
from ....core.valued import Value
from ..interface_types import Posed
from ..refusals import BodyByIdentity, PartialBody
from ..walk import Runnable


# ============================================================================ pytrees

class Handed(Marker):
    '''In a static key, where what was handed to jax goes back.'''


def _opaque(implementation: Any) -> bool:
    '''Whether jax sees nothing inside it: a plain function, a solver and its settings.'''
    return all_leaves((implementation,))


@remembered
def _split_definitions(definitions: OrderedMap) -> tuple[tuple[Any, ...], OrderedMap]:
    '''The implementations that are pytrees, and the definitions with `Handed` at each. Kept on
    the definitions, which a graph shares with the same one on other values.'''
    handed, static = [], []
    for node in definitions.values():
        if is_implemented(node) and not _opaque(implementation_of(node)):
            handed.append(implementation_of(node))
            node = _implemented_by(node, Handed)
        static.append(node)
    return tuple(handed), OrderedMap.trusted(definitions.keys(), static)


def _implemented_by(node: NodeDefinition, implementation: Any) -> NodeDefinition:
    return dataclasses.replace(node, attributes={**node.attributes, Implementation: implementation})


@remembered
def _split(graph: Graph) -> tuple[tuple[Any, ...], Graph]:
    '''What of `graph` is handed to jax, its implementations then its values, and the static key:
    the graph with `Handed` at each.'''
    implementations, definitions = _split_definitions(graph.definitions)
    values = tuple(entry[Value] for entry in graph.places.values() if Value in entry)
    places = OrderedMap.trusted(graph.places.keys(), (
        entry | {Value: Handed} if Value in entry else entry for entry in graph.places.values()))
    return (implementations, values), Graph(definitions, graph.within, places)


def _joined(static: Graph, handed: tuple[Any, ...]) -> Graph:
    '''`_split` undone, on whatever jax hands back.'''
    implementations, values = map(iter, handed)
    definitions = OrderedMap.trusted(static.definitions.keys(), (
        _implemented_by(node, next(implementations)) if node.attributes.get(Implementation) is Handed else node
        for node in static.definitions.values()))
    places = OrderedMap.trusted(static.places.keys(), (
        entry | {Value: next(values)} if Value in entry else entry for entry in static.places.values()))
    return Graph(definitions, static.within, places)


register_pytree_node(Graph, _split, _joined)
# A plan crosses as the graph it made: the ops are how it was made.
register_pytree_node(Plan, lambda plan: ((plan.graph,), plan.keeps),
                     lambda keeps, graph: Plan(*graph, keeps=keeps))
register_pytree_node(Posed, lambda posed: ((posed.interior,), (posed.condition, posed.reports)),
                     lambda static, interior: Posed(*static, *interior))


# ============================================================================ one key, built again

@per_node_check
def check_reassembles[N: Label, V: Place](name: N, node: NodeDefinition[V]
                                          ) -> Iterator[Violation]:
    '''
    The implementation compares by value, so the same graph built twice is one cache key. A bound
    method compares its receiver by identity, and a `functools.partial` defines no `__eq__`; one
    jax sees inside (`jax.tree_util.Partial`) is compared by what it holds.
    '''
    if not is_implemented(node) or not _opaque(implementation := implementation_of(node)):
        return
    if isinstance(implementation, types.MethodType):
        yield BodyByIdentity(name, implementation)
    if isinstance(implementation, functools.partial):
        yield PartialBody(name, implementation)


class JitKeyNodes(ImplementedNodes):
    '''Every node the same key built again. Asks only that what runs it is there, not that it is
    callable.'''
    rules = (check_reassembles,)


class Jittable(Runnable, JitKeyNodes):
    '''A callable graph that, built again, is the same jit cache key.'''
