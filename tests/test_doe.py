'''
A design of experiments: the condition, the op putting one around part of a graph, what it
refuses, and its runs, in a batch and in turn, around a solve and inside one.
'''

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import cottax.assemblies.jax as cx
from cottax.core import (
    ConditionalNode, Cut, Delete, Executable, FunctionalNode, Graph, Nest, Nesting, Plan, Prune,
    Rename, Valid,
)
from cottax.core.conditional import Start
from cottax.core.frozen import answers, violations
from cottax.core.plan.places import Derivation
from cottax.core.implementation import implemented
from cottax.consumers.execution import Drive, Inputs, run
from cottax.core.valued import with_values
from cottax.consumers.execution.refusals import InsideOnly
from cottax.doe import AddDoE, Collected, DoeCondition, Sampled, Samples, Swept
from cottax.doe.consumers.execution import LaxMap, Vmap
from cottax.algebraic import Eq, Relation, AlgebraicCondition
from graphs import refusals
from test_core import Word as W

X, Y, XS, YS = W('x'), W('y'), Samples()(W('x')), Sampled()(W('y'))
DOE = W('doe')
BOTH = pytest.mark.parametrize('backend', [Vmap(), LaxMap()], ids=repr)


def call(fn, reads, owns):
    return implemented(FunctionalNode(tuple(map(W, reads)), tuple(map(W, owns))), fn)


def root(residual, unknown):
    return ConditionalNode(AlgebraicCondition(
        (Relation(W(residual), None, Eq),), (), (W(unknown),), ()))


def graph(**nodes):
    return Graph({W(n): d for n, d in nodes.items()})


def ran(plan, values, *backends):
    '''What a run gives, each problem driven by the first of `backends` accepting it.'''
    return run(with_values((plan + Drive(backends)).graph, values))


def line():
    '''`y = q x`, `q = 2 p` independent of `x`.'''
    return graph(q=call(lambda p: 2. * p, ['p'], ['q']), f=call(lambda x, q: q * x, ['x', 'q'], ['y']))


def solved():
    '''`y = 10 u`, `u` solving `u^2 = x`.'''
    return graph(r=call(lambda u, x: u * u - x, ['u', 'x'], ['r']), s=root('r', 'u'),
                 f=call(lambda u: 10. * u, ['u'], ['y']))


# ================================================================ the condition

def test_it_gives_what_is_swept_and_reads_back_what_is_collected():
    c = DoeCondition((Swept(X, XS),), (Collected(Y, YS),))
    assert (c.owns_inside, c.reads_inside, c.reads_outside, c.owns_outside) == (
        (X,), (Y,), (XS,), (YS,))
    assert not ConditionalNode(c).inside_readable_outside
    assert c.relabel({X: W('a'), YS: W('b')}) == DoeCondition(
        (Swept(W('a'), XS),), (Collected(Y, W('b')),))


def test_it_sweeps_and_collects_something():
    assert [v.lacking for v in violations(DoeCondition, (), (Collected(Y, YS),))] == ['sweeps']
    assert [v.lacking for v in violations(DoeCondition, (Swept(X, XS),), ())] == ['collects']


# ================================================================ the op

def test_the_op_adds_one_node_and_changes_no_other():
    before = line()
    after = AddDoE(DOE, (X,), (Y,)).apply(before)
    assert {n: d for n, d in after.definitions.items() if n != DOE} == dict(before.definitions)
    assert after[DOE].condition == DoeCondition((Swept(X, XS),), (Collected(Y, YS),))
    assert after.boundary_inputs == (W('p'), XS) and YS in after.boundary_outputs
    Executable.prove(after)
    assert Nesting.of(after).interior(DOE).nodes == (W('f'),)       # `q` is run once, outside


def test_a_solve_between_is_nested_and_its_own_nesting_kept():
    inner = graph(a=call(lambda u, v: u - v, ['u', 'v'], ['ra']), sa=root('ra', 'u'),
                  b=call(lambda u, v, x: v - x + u, ['u', 'v', 'x'], ['rb']), sb=root('rb', 'v'),
                  f=call(lambda v: v, ['v'], ['y']))
    inner = Nest(W('sa'), W('sb')).apply(inner)
    after = AddDoE(DOE, (X,), (Y,)).apply(inner)
    assert dict(after.within) == {W('sa'): W('sb'), W('sb'): DOE}
    Executable.prove(after)


def test_a_solve_the_sweep_does_not_reach_stays_outside():
    g = Graph({**line().definitions, W('r'): call(lambda p: p - 1., ['p'], ['rp']),
               W('s'): root('rp', 'p')})
    after = AddDoE(DOE, (X,), (Y,)).apply(g)
    assert not after.within
    Executable.prove(after)


class Metre:
    '''A kind a table keeps: a table of lengths is in metres.'''

@answers((Metre, Samples), (Metre, Sampled))
class _(Derivation):
    def derived(self, value, mint):
        return value


def test_a_table_is_derived_from_what_it_holds():
    '''So each kind says what it keeps; one saying nothing is not carried.'''
    g = dataclasses.replace(line(), places={X: {Metre: 'm', int: 3}, Y: {Metre: 'km'}})
    after = AddDoE(DOE, (X,), (Y,)).apply(g)
    assert dict(after.places[XS]) == {Metre: 'm'} and dict(after.places[YS]) == {Metre: 'km'}


def test_a_table_is_put_elsewhere_by_a_rename():
    '''Onto a table a node computes, what both carry held to agree.'''
    g = Graph({**line().definitions, W('lhs'): call(lambda n: n, ['n'], ['plan'])},
              places={W('plan'): {Metre: 'm'}, X: {Metre: 'm'}})
    put = Rename(DOE, ((XS, W('plan')), (YS, W('out'))))
    after = (Plan(g) + AddDoE(DOE, (X,), (Y,)) + put).graph
    assert (after[DOE].reads_outside, after[DOE].owns_outside) == ((W('plan'),), (W('out'),))
    Executable.prove(after)
    other = dataclasses.replace(g, places={**g.places, W('plan'): {Metre: 'km'}})
    assert [type(v).__name__ for v in refusals(put, AddDoE(DOE, (X,), (Y,)).apply(other))] == [
        'WiredDiffer']


def test_a_place_computed_is_not_swept():
    '''Two nodes owning it is any graph's refusal, so the step freeing it, one of its own, may
    come after.'''
    g = graph(geometry=call(lambda a: a, ['a'], ['x']), f=call(lambda x: 3. * x, ['x'], ['y']))
    swept = Plan(g) + AddDoE(DOE, (X,), (Y,))
    assert [type(v).__name__ for v in Executable.check(swept.graph)] == ['OwnedTwice']
    with pytest.raises(ValueError, match='owned by both'):
        Plan(g, keeps=Valid) + AddDoE(DOE, (X,), (Y,))
    Executable.prove((swept + Delete((W('geometry'),))).graph)
    Executable.prove((Plan(g) + AddDoE(DOE, (W('a'),), (Y,))).graph)            # what that reads
    Executable.prove((Plan(g) + Delete((W('geometry'),)) + AddDoE(DOE, (X,), (Y,))).graph)
    cut = Plan(g) + Cut(X, (W('f'),))
    copy, = cut.graph[W('f')].reads
    Executable.prove((cut + AddDoE(DOE, (copy,), (Y,))).graph)


@pytest.mark.parametrize('op, kind', [
    (AddDoE(DOE, (W('no'),), (Y,)), 'SweepsUnread'),
    (AddDoE(DOE, (X,), (W('p'),)), 'CollectsUncomputed'),
    (AddDoE(DOE, (), (Y,)), 'NothingToSample'),
    (AddDoE(DOE, (X,), ()), 'NothingToSample'),
])
def test_what_is_no_input_or_not_computed_is_refused(op, kind):
    assert [type(v).__name__ for v in refusals(op, line())] == [kind]


def test_what_the_graph_refuses_after():
    '''A collected place the sweep does not move, one read outside per sample, and a place
    swept twice: the rules' of any graph.'''
    kinds = lambda g: [type(v).__name__ for v in Executable.check(g)]
    assert kinds(AddDoE(DOE, (X,), (Y, W('q'))).apply(line())) == ['Constant']
    read = Graph({**line().definitions, W('cost'): call(lambda x: x, ['x'], ['c'])})
    assert kinds(AddDoE(DOE, (X,), (Y,)).apply(read)) == ['InsideReadOutside']
    assert kinds(AddDoE(DOE, (X,), (Y, W('c'))).apply(read)) == []
    assert kinds((Plan(read) + AddDoE(DOE, (X,), (Y,)) + AddDoE(W('two'), (X,), (W('c'),))).graph
                 ) == ['OwnedTwice']


def test_the_outputs_the_sweep_moves_are_collected_when_asked():
    '''`c` depends on `x`, `free` does not, `t` is read on: only `c` is added, and `t` where it
    is named. Without it `c`'s node is refused, reading `x` outside.'''
    g = Graph({**line().definitions, W('cost'): call(lambda x: x, ['x'], ['t']),
               W('more'): call(lambda t: t, ['t'], ['c']), W('off'): call(lambda p: p, ['p'], ['free'])})
    def collected(*args, **kw):
        after = AddDoE(DOE, (X,), *args, **kw).apply(g)
        return after[DOE].reads_inside, [type(v).__name__ for v in Executable.check(after)]
    assert collected((Y,)) == ((Y,), ['InsideReadOutside'])
    assert collected((Y,), collect_outputs=True) == ((Y, W('c')), [])
    assert collected((W('t'),), collect_outputs=True) == ((W('t'), Y, W('c')), [])
    assert collected(collect_outputs=True) == ((Y, W('c')), [])


def test_a_solve_is_nested_for_an_output_collected_unnamed():
    after = AddDoE(DOE, (X,), collect_outputs=True).apply(solved())
    assert after[DOE].reads_inside == (Y,) and dict(after.within) == {W('s'): DOE}
    Executable.prove(after)


def test_an_output_not_wanted_is_pruned_first():
    '''So it need not be collected, though the sweep moves it.'''
    g  = Graph({**line().definitions, W('cost'): call(lambda x: x, ['x'], ['c'])})
    op = AddDoE(DOE, (X,), (Y,))
    assert [type(v).__name__ for v in Executable.check(op.apply(g))] == ['InsideReadOutside']
    Executable.prove((Plan(g) + Prune((Y,)) + op).graph)


# ================================================================ a run

@BOTH
def test_the_model_is_run_per_sample_and_the_tables_paired(backend):
    g = graph(f=call(lambda x, z, p: (x + p * z, x * z), ['x', 'z', 'p'], ['y', 'w']))
    plan = Plan(g) + AddDoE(DOE, (X, W('z')), (Y, W('w')))
    out = ran(plan, {XS: jnp.array([1., 2., 3.]), Samples()(W('z')): jnp.array([10., 20., 30.]),
                     W('p'): 2.}, backend)
    np.testing.assert_allclose(out[YS], [21., 42., 63.])
    np.testing.assert_allclose(out[Sampled()(W('w'))], [10., 40., 90.])
    assert X not in out and Y not in out


@BOTH
def test_a_solve_inside_is_solved_per_sample(backend):
    plan = Plan(solved()) + AddDoE(DOE, (X,), (Y,))
    out = ran(plan, {XS: jnp.array([1., 4., 9.]), Start()(W('u')): 1.}, backend, cx.Newton())
    np.testing.assert_allclose(out[YS], [10., 20., 30.], rtol=1e-4)


@BOTH
def test_a_solve_goes_around_by_hand(backend):
    '''`d` such that the mean of `y = d x` over the samples is 4. The op nests nothing: the
    solve meets the DoE through its results alone.'''
    g = graph(f=call(lambda x, d: d * x, ['x', 'd'], ['y']),
              mean=implemented(FunctionalNode((YS,), (W('r'),)), lambda ys: jnp.mean(ys) - 4.),
              s=root('r', 'd'))
    plan = Plan(g) + AddDoE(DOE, (X,), (Y,))
    assert not plan.graph.within
    out = ran(plan + Nest(DOE, W('s')), {XS: jnp.array([1., 2., 3.]), Start()(W('d')): 1.},
              backend, cx.Newton())
    np.testing.assert_allclose(out[W('d')], 2., rtol=1e-4)
    np.testing.assert_allclose(out[YS], [2., 4., 6.], rtol=1e-4)


@BOTH
def test_one_doe_in_another_is_a_grid(backend):
    z, zs = W('z'), Samples()(W('z'))
    g = graph(f=call(lambda x, z: x + z, ['x', 'z'], ['y']))
    plan = Plan(g) + AddDoE(DOE, (z,), (Y,)) + AddDoE(W('outer'), (X,), (YS,))
    assert dict(plan.graph.within) == {DOE: W('outer')}
    out = ran(plan, {XS: jnp.array([1., 2.]), zs: jnp.array([10., 20., 30.])}, backend)
    np.testing.assert_allclose(out[Sampled()(YS)], [[11., 21., 31.], [12., 22., 32.]])


@BOTH
def test_it_is_jitted_and_differentiated(backend):
    g = (Plan(line()) + AddDoE(DOE, (X,), (Y,)) + Drive((backend,))).graph
    total = lambda p, xs: run(with_values(g, {W('p'): p, XS: xs}))[YS].sum()
    np.testing.assert_allclose(jax.jit(jax.grad(total))(1., jnp.array([1., 2., 3.])), 12.)


def test_a_result_inside_is_refused_saying_where():
    f = cx.flat.function('y')(lambda x: 2. * x)
    at = cx.flat.place
    plan = Plan(cx.flat.declare({'f': f}).graph) + AddDoE(DOE, (at('x'),), (at('y'),)) + Drive((Vmap(),))
    out = cx.flat.run(plan.graph, {Inputs: {Samples()(at('x')): jnp.array([1., 2.])}})
    np.testing.assert_allclose(out[Sampled()(at('y'))], [2., 4.])
    for inside in ('x', 'y'):
        with pytest.raises(InsideOnly.error, match='only inside'):
            out[inside]
    assert at('x') not in out and out.get('x') is None


# ================================================================ a drawing

def test_it_is_drawn_as_its_own_kind():
    svg = cx.render_xdsm_svg(AddDoE(DOE, (X,), (Y,)).apply(line()), blocks=True)
    assert 'DoE (run per sample)' in svg and 'requirement' not in svg
