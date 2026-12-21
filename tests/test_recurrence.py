'''
A recurrence: the condition, the op putting one around part of a graph, what it refuses, and its
runs, around a solve, an ODE's period and a switch, and inside a DoE. One carrying nothing is a
DoE: `test_doe.py`.
'''

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import cottax.assemblies.jax as cx
from cottax.core import ConditionalNode, Executable, FunctionalNode, Graph, Initial, Plan
from cottax.core.conditional import Start
from cottax.core.frozen import violations
from cottax.core.implementation import implemented
from cottax.core.valued import with_values
from cottax.algebraic import AlgebraicCondition, Eq, Relation
from cottax.consumers.execution import Drive, run
from cottax.recurrence import (
    AddDoE, AddRecurrence, All, Carried, Collected, Final, RecurrenceCondition, Swept, is_doe, is_recurrence,
)
from cottax.recurrence.consumers.execution import LaxMap, LaxScan, Vmap
from cottax.recurrence.contracts import Map, Scan
from cottax.switch import AddSwitch
from cottax.switch.consumers.execution import LaxSwitch
from graphs import refusals
from test_core import Word as W

X, TO, OUT, IN = W('x'), W('to'), W('y'), W('w')
X0, XN, WS, YS = Initial()(X), Final()(X), All()(IN), All()(OUT)
LOOP  = W('loop')
CARRY = Carried(X, TO, X0, XN)


def call(fn, reads, owns):
    return implemented(FunctionalNode(tuple(map(W, reads)), tuple(map(W, owns))), fn)


def graph(**nodes):
    return Graph({W(n): d for n, d in nodes.items()})


def ran(plan, values, *backends):
    return run(with_values((plan + Drive(backends)).graph, values))


def line():
    '''`to = a x + w`, `y = 10 x`.'''
    return graph(f=call(lambda a, x, w: a * x + w, ['a', 'x', 'w'], ['to']),
                 h=call(lambda x: 10. * x, ['x'], ['y']))


def step():
    '''`to = a x + w`, nothing else reading `x`.'''
    return Graph({W('f'): line()[W('f')]})


def solved():
    '''`to = u`, `u` solving `u^2 = x + 2`: the recurrence goes to 2.'''
    return graph(r=call(lambda u, x: u * u - x - 2., ['u', 'x'], ['r']),
                 s=ConditionalNode(AlgebraicCondition((Relation(W('r'), None, Eq),), (), (W('u'),), ())),
                 f=call(lambda u: u, ['u'], ['to']))


# ================================================================ the condition

def test_what_it_gives_and_reads_back():
    c = RecurrenceCondition((Swept(IN, WS),), (Collected(OUT, YS),), (CARRY,))
    assert (c.owns_inside, c.reads_inside) == ((X, IN), (TO, OUT))
    assert (c.reads_outside, c.owns_outside) == ((X0, WS), (XN, YS))
    assert c.relabel({X: W('a'), XN: W('b')}).carries == (Carried(W('a'), TO, X0, W('b')),)
    assert RecurrenceCondition(carries=(CARRY,), steps=3).relabel({X: W('a')}).steps == 3


@pytest.mark.parametrize('fields, kinds', [
    (dict(carries=(CARRY,), steps=3), []),
    (dict(carries=(CARRY,), sweeps=(Swept(IN, WS),)), []),
    (dict(carries=(CARRY,)), ['LengthUnsaid']),
    (dict(carries=(CARRY,), sweeps=(Swept(IN, WS),), steps=3), ['LengthSaidTwice']),
    (dict(carries=(CARRY,), steps=0), ['StepsNotACount']),
    (dict(carries=(CARRY,), steps=3.), ['StepsNotACount']),
    (dict(collects=(Collected(OUT, YS),), steps=3), ['NothingVaries']),
])
def test_its_length_is_said_once(fields, kinds):
    assert [type(v).__name__ for v in violations(RecurrenceCondition, **fields)] == kinds


def test_one_carrying_nothing_is_a_doe():
    doe  = RecurrenceCondition((Swept(IN, WS),), (Collected(OUT, YS),))
    loop = RecurrenceCondition(carries=(CARRY,), steps=3)
    assert (is_recurrence(doe), is_doe(doe)) == (True, True)
    assert (is_recurrence(loop), is_doe(loop)) == (True, False)
    assert Scan.accepts(doe) and Scan.accepts(loop)
    assert Map.accepts(doe) and not Map.accepts(loop)


# ================================================================ the op

def test_the_op_adds_one_node_and_nests_a_solve_between():
    after = AddRecurrence(LOOP, {X: TO}, steps=3).apply(solved())
    assert after[LOOP].condition == RecurrenceCondition(carries=(CARRY,), steps=3)
    assert dict(after.within) == {W('s'): LOOP}
    Executable.prove(after)


@pytest.mark.parametrize('op, kind', [
    (AddRecurrence(LOOP, {W('no'): TO}, steps=3), 'CarriesUnread'),
    (AddRecurrence(LOOP, {X: IN}, steps=3), 'CarriesUncomputed'),          # an input
    (AddRecurrence(LOOP, {X: TO, IN: X}, steps=3), 'CarriesUncomputed'),   # a state, as it is
    (AddRecurrence(LOOP, {X: TO}, collect=(X,), steps=3), 'CollectsUncomputed'),
    (AddRecurrence(LOOP, {X: TO}, over=(W('no'),)), 'SweepsUnread'),
    (AddRecurrence(LOOP, {X: TO}), 'LengthUnsaid'),
])
def test_what_it_cannot_carry_is_refused(op, kind):
    assert [type(v).__name__ for v in refusals(op, line())] == [kind]


def test_what_is_carried_depends_on_what_is_inside():
    '''`q` is the same at every step, so it is no step's result.'''
    g = Graph({**step().definitions, W('c'): call(lambda a: a, ['a'], ['q'])})
    after = AddRecurrence(LOOP, {X: TO, IN: W('q')}, steps=3).apply(g)
    assert [type(v).__name__ for v in Executable.check(after)] == ['Constant']


# ================================================================ a run

def test_each_step_starts_from_the_last():
    plan = Plan(line()) + AddRecurrence(LOOP, {X: TO}, (IN,), (OUT, TO))
    out = ran(plan, {W('a'): 2., X0: 1., WS: jnp.array([0., 1., 2.])}, LaxScan())
    np.testing.assert_allclose(out[All()(TO)], [2., 5., 12.])
    np.testing.assert_allclose(out[YS], [10., 20., 50.])
    np.testing.assert_allclose(out[XN], 12.)
    assert X not in out and TO not in out


def test_states_are_carried_together():
    '''Fibonacci: each state's next reads the other's value at the same step, not its next.'''
    g = graph(f=call(lambda x, w: x + w, ['x', 'w'], ['to']), k=call(lambda x: x, ['x'], ['was']))
    plan = Plan(g) + AddRecurrence(LOOP, {X: TO, IN: W('was')}, steps=10)
    out = ran(plan, {X0: 1, Initial()(IN): 0}, LaxScan())
    assert (int(out[XN]), int(out[Final()(IN)])) == (89, 55)


def test_it_is_jitted_and_differentiated():
    g = (Plan(step()) + AddRecurrence(LOOP, {X: TO}, (IN,)) + Drive((LaxScan(),))).graph
    last = lambda a: run(with_values(g, {W('a'): a, X0: 1., WS: jnp.zeros(5)}))[XN]
    np.testing.assert_allclose(jax.jit(last)(2.), 32.)
    np.testing.assert_allclose(jax.jit(jax.grad(last))(2.), 80.)


def test_a_solve_starts_from_the_last_steps_answer():
    '''Its start is a state once it has its driver, and refused, saying so, before.'''
    start = Start()(W('u'))
    op = AddRecurrence(LOOP, {X: TO, start: W('u')}, steps=30)
    assert [type(v).__name__ for v in refusals(op, solved())] == ['CarriesUnread']
    plan = Plan(solved()) + Drive((cx.Newton(),)) + op
    out = ran(plan, {X0: 7., Initial()(start): 1.}, LaxScan())
    np.testing.assert_allclose(out[XN], 2., rtol=1e-4)


def test_a_doe_is_run_by_either_and_a_loop_by_one():
    plan = Plan(line()) + AddDoE(LOOP, (IN,), (TO,))
    values = {W('a'): 2., X: 1., WS: jnp.array([0., 1.])}
    for backend in (LaxScan(), LaxMap(), Vmap()):
        np.testing.assert_allclose(ran(plan, values, backend)[All()(TO)], [2., 3.])
    loop = (Plan(line()) + AddRecurrence(LOOP, {X: TO}, (IN,))).graph
    assert [type(v).__name__ for v in refusals(Drive((Vmap(), LaxMap())), loop)] == ['NoneAccepts']


def test_a_loop_is_swept():
    plan = Plan(step()) + AddRecurrence(LOOP, {X: TO}, (IN,)) + AddDoE(W('doe'), (X0,), (XN,))
    assert dict(plan.graph.within) == {LOOP: W('doe')}
    out = ran(plan, {W('a'): 2., All()(X0): jnp.array([1., 2.]), WS: jnp.zeros(3)}, Vmap(), LaxScan())
    np.testing.assert_allclose(out[All()(XN)], [8., 16.])


def test_a_sampled_controller_of_a_continuous_plant():
    '''`x' = u`, `u` held over each period and switched by a mode with memory: towards 0 above 1,
    off until above 2 again.'''
    flat, at = cx.flat, cx.flat.place

    @flat.function('on')
    def supervisor(x, was_on):
        return jnp.where(was_on, x > 1., x > 2.)

    low, high = flat.function('u_off')(lambda x: 0. * x + .5), flat.function('u_on')(lambda x: 0. * x - 1.)

    @flat.rate('x_to', initial={'x_to': 'x'}, span='span')
    def plant(x_to, u):
        return u + 0. * x_to

    plan = (flat.declare({'low': low, 'high': high}, supervisor, plant)
            + AddSwitch(flat.node('mode'), at('on'), {at('u'): (at('u_off'), at('u_on'))})
            + AddRecurrence(flat.node('loop'), {at('x'): at('x_to'), at('was_on'): at('on')},
                            collect=(at('x_to'), at('on')), steps=6)
            + flat.drive(LaxScan(), LaxSwitch(), cx.Diffrax()))
    assert set(plan.graph.within.values()) == {flat.node('loop')}
    out = flat.run(plan, {cx.Inputs: {Initial()(at('x')): 1.8, Initial()(at('was_on')): False, 'span': (0., 1.)}})
    np.testing.assert_allclose(out[All()(at('x_to'))], [2.3, 1.3, .3, .8, 1.3, 1.8], atol=1e-6)
    assert out[All()(at('on'))].tolist() == [False, True, True, False, False, False]


def test_an_ode_is_carried_from_its_own_initial_value():
    '''Each period starts where the last ended: the ODE's initial value is the loop's state, its
    own at the same purpose, so `cx.initial` names either.'''
    @cx.flat.rate('x', span='span')
    def decay(x):
        return -x

    at, start = cx.flat.place, cx.flat.place(cx.initial('x'))
    plan = (cx.flat.declare(decay) + AddRecurrence(cx.flat.node('loop'), {start: at('x')}, collect=(at('x'),), steps=3)
            + cx.flat.drive(LaxScan(), cx.Diffrax()))
    out = cx.flat.run(plan, {cx.Inputs: {cx.initial(cx.initial('x')): 1., 'span': (0., 1.)}})
    np.testing.assert_allclose(out[cx.every('x')], np.exp([-1., -2., -3.]), rtol=1e-4)
    np.testing.assert_allclose(out[cx.final(cx.initial('x'))], np.exp(-3.), rtol=1e-4)


# ================================================================ a drawing

def test_it_is_drawn_as_its_own_kind():
    g = AddRecurrence(LOOP, {X: TO}, (IN,), (OUT,)).apply(line())
    svg = cx.render_xdsm_svg(g, blocks=True)
    assert 'recurrence (run per step)' in svg and 'DoE' not in svg and 'requirement' not in svg
