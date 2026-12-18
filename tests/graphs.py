'''The graph constructors the tests share, and `refusals`.'''

import dataclasses
from typing import Any

from jax.tree_util import GetAttrKey, tree_leaves_with_path

from cottax.core.frozen import OrderedMap

from cottax.core.maths.graph import Graph
from cottax.core import Condition, ConditionalNode, FunctionalNode, NodeDefinition
from cottax.core.conditional import Driver
from cottax.core.realisation import implemented
from cottax.pytree.path import NodePath, VarPath
from cottax.relational import Eq, Min, Objective, Relation, RelationalCondition


def node_of(definition):
    '''`definition` as a graph binds it: a bare condition as the node holding it.'''
    return ConditionalNode(definition) if isinstance(definition, Condition) else definition


def interior(reads, owns, fn) -> Graph:
    '''An interior of one node, `fn` of `reads`: what a problem written in closed form is posed with.'''
    return Graph(OrderedMap({NodePath((GetAttrKey('body'),)):
                             implemented(FunctionalNode(tuple(reads), tuple(owns)), fn)}))


def graph_of(definitions, within=()) -> Graph:
    '''A nesting graph over its bindings and its pairs, each a mapping or pairs; a bare
    condition is bound as the node holding it (`node_of`).'''
    pairs = definitions.items() if hasattr(definitions, 'items') else definitions
    return Graph(OrderedMap((n, node_of(d)) for n, d in pairs),
                        OrderedMap(within))


def three_problems(*nesting: tuple[str, str]) -> Graph:
    '''
    Three problems on one cycle, shaped as ASO: `p` minimises `f` over `z`, the fixed point
    `q` holds its copy `yh` of `y1`, and `r` minimises `f` over `x`. `a` reads `yh` and `b`
    is `r`'s discipline; both read `z`. `nesting` is `(inner, outer)` pairs by name. The
    drawings are pinned on four of its nestings: none; `r` in `q` alone; `q` and `r` in
    `p`, with nothing between them; `r` in `q` in `p`, which is executable.
    '''
    def V(k): return VarPath((GetAttrKey(k),))
    def N(k): return NodePath((GetAttrKey(k),))
    def call(reads, owns):
        return implemented(FunctionalNode(tuple(map(V, reads)), tuple(map(V, owns))),
                                   lambda *a: 0.0)
    return graph_of({
        N('p')  : RelationalCondition((), (Objective(V('f'), Min),), (V('z'),), ()),
        N('q')  : RelationalCondition((Relation(V('yh'), V('y1'), Eq),), (), (V('yh'),), ()),
        N('r')  : RelationalCondition((), (Objective(V('f'), Min),), (V('x'),), ()),
        N('a')  : call(['z', 'yh'], ['y2']),
        N('b')  : call(['z', 'x', 'y2'], ['y1']),
        N('obj'): call(['x', 'y1', 'y2'], ['f']),
    }, tuple((N(inner), N(outer)) for inner, outer in nesting))


NOTHING_NESTED = ()
'''`three_problems`' nestings: none.'''
UNORDERED_IN_P = (('q', 'p'), ('r', 'p'))
'''`q` and `r` in `p`, nothing between them.'''
NESTED = (('r', 'q'), ('q', 'p'))
'''`r` in `q` in `p`: executable.'''
NESTED_BESIDE_P = (('r', 'q'),)
'''`r` in `q`, `p` beside them nested in nothing: a nesting inside a component no single
problem answers.'''


def graph_from_pytree(pytree: Any) -> Graph:
    '''A graph of the node definitions in a pytree, each named by its key path, in
    flatten order (a dict's keys sorted).'''
    def is_node(x: Any) -> bool:
        return isinstance(x, (NodeDefinition, Condition))

    return graph_of((NodePath(keys), leaf)
                    for keys, leaf in tree_leaves_with_path(pytree, is_leaf=is_node)
                    if is_node(leaf))


def functional(members, reads, owns) -> FunctionalNode:
    '''A box as a computation, for `Graph.contracted`: what the cut analysis keeps.'''
    return FunctionalNode(reads, owns)


def driven(node: ConditionalNode, family, places=()) -> ConditionalNode:
    '''`node` with a `family` driver, its roles at `places`: a fixture's driven node, built by
    hand rather than by `AssignDriver`.'''
    return dataclasses.replace(node, driver=Driver(family, places))


def raised(fn, *args, **kwargs) -> tuple:
    '''Why `fn(*args, **kwargs)` is refused, as data: the refusal's `violations`, empty when
    it is not.'''
    try:
        fn(*args, **kwargs)
    except Exception as exception:
        if hasattr(exception, 'violations'):
            return exception.violations
        if hasattr(exception, 'violation'):                 # raised alone, by `Violation.raised`
            return (exception.violation,)
        raise
    return ()


def refusals(op, graph) -> tuple:
    '''Why `op` does not apply to `graph`, as data: the refusal's `violations`, empty when
    it applies.'''
    return raised(op.apply, graph)
