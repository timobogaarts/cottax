'''
`execution.engines.jax`: a graph as a pytree, its arrays traced at every depth a solver is handed,
and `Jittable`, a graph that built again is the same jit cache key.
'''

from cottax.core import Plan

import functools

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from cottax.core.implementation import implementation_of
from cottax.core.conditional import Start
from cottax.core.frozen import OrderedMap
import cottax.assemblies.jax as cx
from cottax.consumers.execution import write_back
from cottax.core.valued import WithValues, values_of, with_values
from cottax.consumers.execution.refusals import BodyByIdentity, PartialBody
from cottax.consumers.execution.engines.jax import Jittable
import purposes as PURPOSES
from graphs import graph_of
from test_execution_jax import NESTED, SQUARE, N, V, call
from cottax.consumers.execution import run


@pytest.fixture(autouse=True)
def x64():
    with jax.enable_x64(True):
        yield


def graph_with(body):
    '''`SQUARE`'s graph, its first body replaced.'''
    return graph_of(dict(SQUARE.definitions) | {N('mid'): call([V('u')], [V('w')], body)})


def kinds(graph) -> list[type]:
    return [type(v) for v in Jittable.check(graph)]


class Scaled(eqx.Module):
    '''A callable carrying an array: the value lives in the graph.'''
    factor : jnp.ndarray

    def __call__(self, u):
        return u * self.factor


class Times:
    def by(self, u):
        return u * 1.0


def test_a_graph_of_module_functions_and_frozen_solvers_is_a_jit_graph():
    assert kinds(SQUARE) == []
    assert kinds(NESTED) == []


def test_a_bound_method_is_refused():
    assert kinds(graph_with(Times().by)) == [BodyByIdentity]


def test_a_partial_is_refused():
    assert kinds(graph_with(functools.partial(lambda u, k: u * k, k=1.0))) == [PartialBody]


def test_a_partial_jax_sees_inside_is_the_same_key_built_again():
    traces = []

    @eqx.filter_jit
    def go(graph):
        traces.append(1)
        return run(graph)[V('r')]

    for k in (1.0, 2.0):
        graph = with_values(graph_with(jax.tree_util.Partial(jnp.multiply, jnp.asarray(k))), GIVEN)
        Jittable.prove(graph)
        assert float(go(graph)) == pytest.approx(0.0, abs=1e-8)
    assert len(traces) == 1


# ---------------------------------------------------------------- a graph as a pytree

GIVEN = OrderedMap({V('z'): jnp.asarray(9.0), PURPOSES.Start()(V('u')): jnp.asarray(1.0)})


def test_what_crosses_is_the_values_and_the_arrays_in_an_implementation():
    graph  = with_values(graph_with(Scaled(jnp.asarray(2.0))), GIVEN)
    leaves, tree = jax.tree.flatten(graph)
    assert [float(x) for x in leaves] == [2.0, 9.0, 1.0]
    back = jax.tree.unflatten(tree, leaves)
    assert [*back.nodes] == [*graph.nodes] and back.places.keys() == graph.places.keys()
    assert values_of(back) == values_of(graph) and jax.tree.structure(back) == tree
    assert jax.tree.leaves(SQUARE) == [] and jax.tree.unflatten(jax.tree.structure(SQUARE), []) == SQUARE


def test_one_trace_serves_every_value_and_every_weight_in_a_solve():
    '''`w = k u` and `w^2 = z`, so `u = sqrt(z) / k`: the weight `k` is inside a Newton solve.'''
    traces = []

    @eqx.filter_jit
    def go(graph):
        traces.append(1)
        return run(graph)[V('u')]

    for k, z in ((1.0, 9.0), (2.0, 9.0), (2.0, 16.0)):
        graph = with_values(graph_with(Scaled(jnp.asarray(k))), GIVEN | {V('z'): jnp.asarray(z)})
        assert float(run(graph)[V('u')]) == pytest.approx(z ** 0.5 / k, rel=1e-8)
        assert float(go(graph)) == pytest.approx(z ** 0.5 / k, rel=1e-8)
    assert len(traces) == 1


def test_a_gradient_comes_back_as_a_graph():
    graph = with_values(graph_with(Scaled(jnp.asarray(2.0))), GIVEN)
    slope = eqx.filter_grad(lambda g: run(g)[V('u')])(graph)
    assert float(values_of(slope)[V('z')]) == pytest.approx(1 / (2 * 3.0 * 2.0), rel=1e-6)
    assert float(implementation_of(slope[N('mid')]).factor) == pytest.approx(-3.0 / 4.0, rel=1e-6)


def test_every_shape_and_the_jaxpr_without_computing_anything():
    graph = with_values(graph_with(Scaled(jnp.asarray(2.0))), GIVEN)
    shapes = eqx.filter_eval_shape(run, graph)
    assert shapes[V('u')] == jax.ShapeDtypeStruct((), jnp.float64)
    jaxpr, *_ = eqx.filter_make_jaxpr(run)(graph)
    assert len(jaxpr.jaxpr.invars) == 3


def test_a_plan_crosses_as_the_graph_it_made():
    plan = Plan(SQUARE) + WithValues(GIVEN)
    back = jax.tree.unflatten(*reversed(jax.tree.flatten(plan)))
    assert back.ops == () and back.graph.definitions == plan.graph.definitions
    assert float(eqx.filter_jit(lambda p: run(p.graph)[V('u')])(plan)) == pytest.approx(3.0, rel=1e-8)


def test_a_jit_graph_runs_on_a_structure():
    tree = {'z': 9.0, 'u': None, 'w': None, 'r': None}
    graph = SQUARE
    Jittable.prove(graph)
    out  = cx.flat.run(graph, {Start: {V('u'): 1.0}}, read_from={cx.Inputs: tree}).into(tree)
    assert out['u'] == pytest.approx(3.0, rel=1e-10)


def test_a_run_on_a_structure_is_read_outside_a_jit_run_inside_and_written_outside():
    '''The data is read and written outside the trace; the values cross it as arrays, so one
    trace serves every tree.'''
    graph = SQUARE
    Jittable.prove(graph)
    traces = []

    @eqx.filter_jit
    def go(graph, values):
        traces.append(1)
        return run(with_values(graph, values))

    for z in (4.0, 9.0, 16.0):
        tree   = {'z': z, 'u': 1.0, 'w': None, 'r': None}
        given  = cx.flat.resolve(graph, read_from={cx.Inputs: tree, Start: tree})
        values = go(graph, OrderedMap((p, jnp.asarray(v)) for p, v in given.items()))
        out    = write_back(graph, tree, values)
        assert out['u'] == pytest.approx(z ** 0.5, rel=1e-10) and out['z'] == z
    assert len(traces) == 1
