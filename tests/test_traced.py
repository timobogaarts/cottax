'''
The run traced by jax with nothing computed, for every place's shape, and the run refusing a
miscount and naming the node a failure came from, traced or not.
'''

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import cottax.assemblies.jax as cx
from cottax.consumers.execution import Runnable
from cottax.core.valued import with_values
from cottax.consumers.execution.refusals import ReturnedUnlike
from cottax.consumers.execution import run

flat = cx.flat
v = flat.place


@pytest.fixture(autouse=True)
def x64():
    with jax.enable_x64(True):
        yield


def graph(*models):
    built = cx.absolute.declare(*models).graph
    Runnable.prove(built)
    return built


def two(a):
    return a, 2 * a, 3 * a


def test_a_run_refuses_a_miscount_naming_the_node():
    g = graph(flat.function(two, 'b', 'c'))
    with pytest.raises(ValueError) as refused:
        run(with_values(g, {v('a'): 1.0}))
    assert refused.value.args[0] == ReturnedUnlike(
        cx.absolute.node('two'), 2, (v('b'), v('c')), '3 values').message


def shapes(graph, values):
    '''Every place's shape, nothing computed.'''
    return eqx.filter_eval_shape(run, with_values(graph, values))


def test_one_output_takes_the_whole_return_value():
    g = graph(flat.function(two, 'b'))
    shaped = shapes(g, {v('a'): jnp.asarray(1.0)})[v('b')]
    assert [(s.shape, s.dtype) for s in shaped] == [((), jnp.float64)] * 3


def test_every_place_is_shaped_from_shapes_alone():
    @flat.function('b', 'c')
    def split(a, n):
        return a[:n], jnp.sum(a)

    g = graph(split)
    found = shapes(g, {v('a'): jax.ShapeDtypeStruct((5,), jnp.float32), v('n'): 2})   # a setting stays a value
    assert found[v('b')] == jax.ShapeDtypeStruct((2,), jnp.float32)
    assert found[v('c')] == jax.ShapeDtypeStruct((), jnp.float32)
    assert found[v('n')] == 2


def test_a_solve_is_traced_whole_and_its_interior_shaped():
    @flat.residual('u')
    def square(u, z):
        return u * u - z

    model = cx.absolute.declare(square) + cx.flat.drive(cx.Newton())
    g = model.graph
    Runnable.prove(g)
    start = flat.place(cx.start('u'))
    found = shapes(g, {v('z'): jnp.zeros(3), start: jnp.ones(3)})
    assert found[v('u')] == jax.ShapeDtypeStruct((3,), jnp.float64)
    assert found[flat.place(cx.cond('u'))] == jax.ShapeDtypeStruct((3,), jnp.float64)


def numpyish(a):
    return float(np.asarray(a).sum())


def test_a_failure_in_a_trace_names_its_node():
    '''A miscount, a body jax cannot trace, and shapes that do not match.'''
    @flat.function('c')
    def add(a, b):
        return a + b

    three, four = (jax.ShapeDtypeStruct((n,), jnp.float64) for n in (3, 4))
    with pytest.raises(ValueError) as refused:
        shapes(graph(flat.function(two, 'b', 'c')), {v('a'): three})
    assert type(refused.value.violation) is ReturnedUnlike
    for model, given, name in ((flat.function(numpyish, 'd'), {v('a'): three}, 'numpyish'),
                               (add, {v('a'): three, v('b'): four}, 'add')):
        with pytest.raises(Exception) as failed:
            shapes(graph(model), given)
        assert f"raised at node NodePath(['{name}'])" in failed.value.__notes__


def test_a_failure_in_a_plain_run_names_its_node():
    try:
        run(with_values(graph(flat.function(numpyish, 'b')),
                            {v('a'): 'not a number'}))
    except Exception as e:
        assert "raised at node NodePath(['numpyish'])" in e.__notes__
    else:
        raise AssertionError('the run should fail')


def test_a_violation_raised_carries_itself():
    refused = ReturnedUnlike(cx.absolute.node('two'), 2, (v('b'), v('c')), '3 values')
    assert refused.raised.violation is refused
