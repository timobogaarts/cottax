'''A graph and a value at exactly each of its boundary inputs (`GraphWithValues`), and running it
(`run`). The execution's, not the maths': a value at a place is a run's input, not the graph's.'''

from collections.abc import Iterator
from typing import Any

from ...core import Graph, Label, Place
from ...core.frozen import Frozen, OrderedMap, Violation, as_ordered_map, checked, converted
from .refusals import InputMissing, NotAPlace, OwnedGiven
from .walk import Env, Runnable, call_enclosing, walk


def check_every_input_given(g: 'GraphWithValues') -> Iterator[Violation]:
    if missing := tuple(p for p in g.graph.boundary_inputs if p not in g.values):
        yield InputMissing(missing)


def check_nothing_owned_given(g: 'GraphWithValues') -> Iterator[Violation]:
    owned = set(g.graph.owned_variables)
    if given := tuple(p for p in g.values if p in owned):
        yield OwnedGiven(given)


def check_only_inputs_given(g: 'GraphWithValues') -> Iterator[Violation]:
    known = set(g.graph.variables)
    if extra := tuple(p for p in g.values if p not in known):
        yield NotAPlace(extra)


class GraphWithValues[G: Graph, V: Place](Frozen):
    '''
    A graph and a value at exactly each of its boundary inputs. Its checks read the graph's
    structure alone, so any proof holds; a consumer says which it takes (`Runnable.check`).
    '''

    graph  : G
    values : OrderedMap[V, Any] = converted(as_ordered_map)

    checks = (check_every_input_given, check_nothing_owned_given, check_only_inputs_given)


@checked(Runnable.check)
def run[N: Label, V: Place](valued: GraphWithValues[Graph[N, V], V]
                            ) -> OrderedMap[V, Any]:
    '''Every place with a value: the inputs, and everything the graph computes but what is inside
    an encloser and not readable outside it (`inside_readable_outside`), which has no one value.'''
    env = Env(valued.values)
    walk(valued.graph, env, call_enclosing)
    return OrderedMap.trusted(tuple(env.values), env.values.values())
