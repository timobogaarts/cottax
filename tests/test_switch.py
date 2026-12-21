'''
A switch: the condition, the op putting one after its arms, which nodes it takes inside, what it
refuses, and its runs: only the arm selected, inside a solve, and inside a DoE.
'''

import dataclasses
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import cottax.assemblies.jax as cx
from cottax.core import ConditionalNode, Executable, FunctionalNode, Graph, Nest, Plan, Prune
from cottax.core.conditional import Start
from cottax.core.frozen import answers, violations
from cottax.core.plan.places import Derivation
from cottax.core.implementation import implemented
from cottax.core.valued import with_values
from cottax.consumers.execution import Drive, run
from cottax.consumers.visualization.matrix import matrix_struct
from cottax.consumers.visualization.sequencing import coarsened, sequence
from cottax.consumers.visualization.xdsm_struct import key_entries, xdsm_struct
from cottax.consumers.visualization.style import TERRACOTTA
from cottax.recurrence import AddDoE, All
from cottax.recurrence.consumers.execution import LaxMap, Vmap
from cottax.algebraic import Eq, Relation, AlgebraicCondition
from cottax.switch import AddSwitch, Arm, Chosen, Handed, SwitchCondition
from cottax.switch.consumers.execution import LaxSwitch, PythonSwitch
from graphs import refusals
from test_core import Word as W

X, Y, I, Y1, Y2 = map(W, ('x', 'y', 'i', 'y1', 'y2'))
SW  = W('mode')
ARM = Arm(SW)
PICK = AddSwitch(SW, I, {Y: (Y1, Y2)})
BOTH = pytest.mark.parametrize('backend', [LaxSwitch(), PythonSwitch()], ids=repr)


def call(fn, reads, owns):
    return implemented(FunctionalNode(tuple(map(W, reads)), tuple(map(W, owns))), fn)


def root(residual, unknown):
    return ConditionalNode(AlgebraicCondition(
        (Relation(W(residual), None, Eq),), (), (W(unknown),), ()))


def graph(**nodes):
    return Graph({W(n): d for n, d in nodes.items()})


def kinds(found):
    return [type(v).__name__ for v in found]


def inside(g, at=SW):
    '''The nodes reading what the switch hands on, and its arms outside.'''
    copies = set(g[at].owns_inside)
    return {str(n) for n in g.nodes if copies & set(g[n].reads)}, g[at].condition.arms_outside


def ran(plan, values, *backends):
    return run(with_values((plan + Drive(backends)).graph, values))


def two(first=lambda x: x + 1., second=lambda x: 10. * x):
    return graph(f1=call(first, ['x'], ['y1']), f2=call(second, ['x'], ['y2']),
                 g=call(lambda y: 2. * y, ['y'], ['z']))


# ================================================================ the condition

def test_it_hands_on_and_chooses():
    c = SwitchCondition(I, (Handed(X, ARM(X)),), (Chosen(Y, (Y1, Y2)),), arms_outside=(Y2,))
    assert (c.owns_inside, c.reads_inside, c.reads_outside, c.owns_outside) == (
        (ARM(X),), (Y1,), (I, X, Y2), (Y,))
    assert not ConditionalNode(c).inside_readable_outside
    assert c.relabel({X: W('a'), Y2: W('b'), I: W('j')}) == SwitchCondition(
        W('j'), (Handed(W('a'), ARM(X)),), (Chosen(Y, (Y1, W('b'))),), arms_outside=(W('b'),))


def test_the_arms_are_alike_and_those_outside_among_them():
    of = lambda chooses, outside=(): kinds(violations(SwitchCondition, I, (), chooses, outside))
    assert of((Chosen(Y, (Y1,)),)) == ['ArmsUnlike'] and of(()) == ['StatesNothing']
    assert of((Chosen(Y, (Y1, Y2)), Chosen(W('z'), (Y1, Y2, X)))) == ['ArmsUnlike']
    assert of((Chosen(Y, (Y1, Y2)),), (X,)) == ['OutsideNoArm']


# ================================================================ the op

def test_two_switches_hand_on_under_names_of_their_own():
    assert ARM(X) != Arm(W('other'))(X) and str(ARM) == f'^arm({SW})'
    g = Graph({**two().definitions, W('h1'): call(lambda x: x, ['x'], ['w1']),
               W('h2'): call(lambda x: x, ['x'], ['w2'])})
    both = Plan(g) + PICK + AddSwitch(W('other'), I, {W('w'): (W('w1'), W('w2'))})
    Executable.prove(both.graph)


def test_the_arms_go_inside_and_nothing_else_changes():
    before = two()
    after  = PICK.apply(before)
    assert after[SW].condition == SwitchCondition(I, (Handed(X, ARM(X)),), (Chosen(Y, (Y1, Y2)),))
    assert after[W('g')] == before[W('g')] and after[W('f1')].reads == (ARM(X),)
    assert set(after.boundary_inputs) == {X, I} and not after.within
    Executable.prove(after)


def test_what_is_needed_elsewhere_or_depends_on_nothing_stays_outside():
    '''`a` feeds one arm and `b` both, so both go inside. `t` is read elsewhere too, `c` is a
    constant and `s` gives the selector: each runs whatever is selected.'''
    g = graph(a=call(lambda x: x, ['x'], ['va']), b=call(lambda x: x, ['x'], ['vb']),
              t=call(lambda x: x, ['x'], ['vt']), c=call(lambda: 1., [], ['vc']),
              s=call(lambda vs: 0, ['vs'], ['i']), s0=call(lambda x: x, ['x'], ['vs']),
              f1=call(lambda *a: sum(a), ['va', 'vb', 'vt'], ['y1']),
              f2=call(lambda *a: sum(a), ['vb', 'vc', 'vs'], ['y2']),
              other=call(lambda t: t, ['vt'], ['out']))
    after = PICK.apply(g)
    assert inside(after) == ({'a', 'b', 'f1', 'f2'}, ())
    assert {h.place for h in after[SW].condition.hands} == {X, W('vt'), W('vc'), W('vs')}
    Executable.prove(after)


def test_an_arm_not_computed_for_the_switch_alone_is_outside():
    off = AddSwitch(SW, I, {Y: (W('zero'), Y2)}).apply(two())           # an input of its own
    assert inside(off) == ({'f2'}, (W('zero'),)) and W('zero') in off.boundary_inputs
    read = Graph({**two().definitions, W('r'): call(lambda y: y, ['y1'], ['out'])})
    assert inside(PICK.apply(read)) == ({'f2'}, (Y1,))                  # read elsewhere
    assert inside(AddSwitch(SW, I, {Y: (X, Y2)}).apply(two())) == ({'f2'}, (X,))   # passed on
    for g in (off, PICK.apply(read)):
        Executable.prove(g)


def test_pruning_a_reader_not_wanted_lets_an_arm_inside():
    '''Before the switch: added first, it has read what is inside off the graph already.'''
    read = Plan(Graph({**two().definitions, W('r'): call(lambda y: y, ['y1'], ['out'])}))
    assert inside((read + Prune((Y1, Y2)) + PICK).graph) == ({'f1', 'f2'}, ())
    assert inside((read + PICK + Prune((Y,))).graph) == ({'f2'}, (Y1,))


class Metre:
    '''A kind what is handed on keeps.'''

@answers((Metre, Arm))
class _(Derivation):
    def derived(self, value, mint):
        return value


def test_what_is_handed_on_is_derived_from_what_it_copies():
    g = dataclasses.replace(two(), places={X: {Metre: 'm', int: 3}})
    assert dict(PICK.apply(g).places[ARM(X)]) == {Metre: 'm'}


def solving():
    '''`y2 = 10 u`, `u` solving `u^2 = x`; `y1 = x + 1`.'''
    return graph(f1=call(lambda x: x + 1., ['x'], ['y1']),
                 r=call(lambda u, x: u * u - x, ['u', 'x'], ['r']), s=root('r', 'u'),
                 f2=call(lambda u: 10. * u, ['u'], ['y2']))


def test_a_solve_in_an_arm_is_nested():
    after = PICK.apply(solving())
    assert dict(after.within) == {W('s'): SW}
    Executable.prove(after)


def looped(**more):
    '''`d` solving `y - 6 = 0`, `y` the arm's at `d`: the solve is in the switch's loop.'''
    return graph(f1=call(lambda d: 2. * d, ['d'], ['y1']), f2=call(lambda d: 3. * d, ['d'], ['y2']),
                 res=call(lambda y: y - 6., ['y'], ['rd']), outer=root('rd', 'd'), **more)


def test_a_solve_the_switch_is_in_the_loop_of_stays_around():
    '''Also where its residual reads its unknown itself, which closes a loop with no switch.'''
    for g in (looped(), Graph({**looped().definitions,
                               W('res'): call(lambda y, d: y - 6. + 0. * d, ['y', 'd'], ['rd'])})):
        after = PICK.apply(g)
        assert inside(after) == ({'f1', 'f2'}, ()) and dict(after.within) == {SW: W('outer')}
        Executable.prove(after)


def in_an_arm_in_a_loop():
    '''As `looped`, the second arm through a solve of its own: `u = d`, `y2 = 3 u`.'''
    return Graph({**looped().definitions, W('ru'): call(lambda u, d: u - d, ['u', 'd'], ['ru']),
                  W('s'): root('ru', 'u'), W('f2'): call(lambda u: 3. * u, ['u'], ['y2'])})


def test_a_solve_in_an_arm_and_one_around_are_told_apart_by_their_nesting():
    '''Either could be around the other, so it is not guessed.'''
    with pytest.raises(ValueError, match='nothing says which is around'):
        PICK.apply(in_an_arm_in_a_loop())
    after = (Plan(in_an_arm_in_a_loop()) + Nest(W('s'), W('outer')) + PICK).graph
    assert dict(after.within) == {W('s'): SW, SW: W('outer')}
    Executable.prove(after)


def test_a_switch_the_loop_runs_through_is_not_around():
    '''`first` gives `y`, an arm of the other gives `w` from it, and the solve takes the loop:
    in either order, and without a `Nest`.'''
    g = graph(f1=call(lambda u: u, ['u'], ['y1']), f2=call(lambda u: 2. * u, ['u'], ['y2']),
              g1=call(lambda y: y + 1., ['y'], ['w1']), g2=call(lambda u: 3. * u, ['u'], ['w2']),
              res=call(lambda w: w - 7., ['w'], ['ru']), s=root('ru', 'u'))
    first, then = W('first'), W('then')
    one, two_ = AddSwitch(first, I, {Y: (Y1, Y2)}), AddSwitch(then, W('j'), {W('w'): (W('w1'), W('w2'))})
    flowing, against = Plan(g) + one + two_, Plan(g) + two_ + one
    assert dict(flowing.graph.within) == {first: then, then: W('s')}
    assert dict(against.graph.within) == {first: W('s'), then: W('s')}      # `first` always run
    for plan in (flowing, against):
        Executable.prove(plan.graph)
        out = ran(plan, {I: 1, W('j'): 0, Start()(W('u')): 1.}, LaxSwitch(), cx.Newton())
        np.testing.assert_allclose(float(out[W('u')]), 3., rtol=1e-4)


def test_a_loop_no_solve_takes_is_refused():
    g = graph(f1=call(lambda t: t, ['t'], ['y1']), f2=call(lambda t: t, ['t'], ['y2']),
              back=call(lambda y: y, ['y'], ['t']))
    with pytest.raises(ValueError, match='which no solve takes'):
        PICK.apply(g)


def test_what_is_refused():
    assert kinds(refusals(AddSwitch(W('f1'), I, {Y: (Y1, Y2)}), two())) == ['SwitchNameTaken']
    assert kinds(refusals(AddSwitch(SW, I, {Y1: (Y1, Y2)}), two())) == ['ChoosesComputed']
    with pytest.raises(ValueError, match='by the arms'):
        AddSwitch(SW, I, {Y: (X, W('p'))}).apply(two())
    side = Graph({**two().definitions, W('f1'): call(lambda x: (x, x), ['x'], ['y1', 'side'])})
    late = Graph({**PICK.apply(side).definitions, W('r'): call(lambda s: s, ['side'], ['out'])})
    assert kinds(Executable.check(late)) == ['InsideReadOutside']       # read once it is inside


# ================================================================ a run

@BOTH
def test_the_arm_selected_is_run(backend):
    for i, y in enumerate((4., 30.)):
        out = ran(Plan(two()) + PICK, {X: 3., I: i}, backend)
        assert (out[Y], out[W('z')]) == (y, 2. * y) and Y1 not in out


@BOTH
def test_several_places_and_arms_outside_are_chosen_together(backend):
    g = graph(f1=call(lambda x: (x, 2. * x), ['x'], ['y1', 'w1']), f2=call(lambda x: -x, ['x'], ['y2']))
    plan = Plan(g) + AddSwitch(SW, I, {Y: (Y1, Y2, X), W('w'): (W('w1'), W('zero'), W('zero'))})
    got = [tuple(float(out[p]) for p in (Y, W('w')))
           for i in range(3) for out in [ran(plan, {X: 3., I: i, W('zero'): 0.}, backend)]]
    assert got == [(3., 6.), (-3., 0.), (3., 0.)]


def counted(seen):
    '''`two`, noting in `seen` each arm that is run, at run time.'''
    def noting(name, fn):
        def run(x):
            jax.debug.callback(lambda _: seen.append(name), x)
            return fn(x)
        return run
    return two(noting('f1', lambda x: x + 1.), noting('f2', lambda x: 10. * x))


@BOTH
def test_only_the_arm_selected_is_run(backend):
    seen = []
    ran(Plan(counted(seen)) + PICK, {X: 3., I: 1}, backend)
    jax.effects_barrier()
    assert seen == ['f2']


def test_what_is_selected_may_be_traced_and_is_differentiated():
    g = (Plan(two()) + PICK + Drive((LaxSwitch(),))).graph
    slope = jax.jit(jax.grad(lambda x, i: run(with_values(g, {X: x, I: i}))[Y]))
    assert [float(slope(3., i)) for i in (0, 1)] == [1., 10.]
    assert float(run(with_values(g, {X: 3., I: jnp.array(True)}))[Y]) == 30.
    assert float(run(with_values(g, {X: 3., I: 7}))[Y]) == 30.                # the nearest arm


def test_a_plain_choice_never_calls_the_others():
    '''So they may differ in shape, or not run at all. It wants the value, and one in range.'''
    def fails(x):
        raise AssertionError('called')
    plan = Plan(two(fails, lambda x: jnp.full(3, x))) + PICK
    np.testing.assert_allclose(ran(plan, {X: 3., I: 1}, PythonSwitch())[Y], [3., 3., 3.])
    assert ran(Plan(two()) + PICK, {X: 3., I: jnp.array(True)}, PythonSwitch())[Y] == 30.
    g = (Plan(two()) + PICK + Drive((PythonSwitch(),))).graph
    for i in (2, -1):
        with pytest.raises(IndexError, match='2 arms'):
            run(with_values(g, {X: 3., I: i}))
    with pytest.raises(TypeError, match='use `LaxSwitch`'):
        jax.jit(lambda i: run(with_values(g, {X: 3., I: i}))[Y])(1)


@BOTH
def test_a_solve_in_an_arm_is_solved(backend):
    got = [float(ran(Plan(solving()) + PICK, {X: 9., I: i, Start()(W('u')): 1.}, backend, cx.Newton())[Y])
           for i in (0, 1)]
    np.testing.assert_allclose(got, [10., 30.], rtol=1e-4)


def test_it_is_solved_through():
    '''A switch in a solve's loop, one arm with a solve of its own.'''
    plan = Plan(in_an_arm_in_a_loop()) + Nest(W('s'), W('outer')) + PICK
    starts = {Start()(W('d')): 1., Start()(W('u')): 1.}
    got = [float(ran(plan, {I: i} | starts, LaxSwitch(), cx.Newton())[W('d')]) for i in (0, 1)]
    np.testing.assert_allclose(got, [3., 2.], rtol=1e-4)


def test_a_plain_choice_in_a_solve():
    '''A Python number stays one through jax's solver; an array is traced there and refused.'''
    plan, start = Plan(looped()) + PICK, {Start()(W('d')): 1.}
    out = ran(plan, {I: 1} | start, PythonSwitch(), cx.Newton())
    np.testing.assert_allclose(float(out[W('d')]), 2., rtol=1e-4)
    with pytest.raises(TypeError, match='use `LaxSwitch`'):
        ran(plan, {I: jnp.array(1)} | start, PythonSwitch(), cx.Newton())


@pytest.mark.parametrize('each, runs', [(Vmap(), ['f1', 'f2']), (LaxMap(), ['f1', 'f2', 'f2'])], ids=repr)
def test_a_selector_is_swept(each, runs):
    '''Per sample its own arm; in a batch every arm runs for every sample.'''
    seen = []
    plan = Plan(counted(seen)) + PICK + AddDoE(W('doe'), (I,), (Y, W('z')))
    assert dict(plan.graph.within) == {SW: W('doe')}
    Executable.prove(plan.graph)
    out = ran(plan, {X: 3., All()(I): jnp.array([0, 1, 1])}, each, LaxSwitch())
    jax.effects_barrier()
    np.testing.assert_allclose(out[All()(Y)], [4., 30., 30.])
    if isinstance(each, LaxMap):
        assert sorted(seen) == runs
    else:
        assert set(seen) == set(runs) and len(seen) > 3


def test_it_is_added_inside_a_doe():
    '''The DoE was there first: the switch is nested in it, being in its loop.'''
    plan = Plan(two()) + PICK + AddDoE(W('doe'), (X,), (W('z'),))
    other = graph(f1=call(lambda x: x + 1., ['x'], ['y1']), f2=call(lambda x: 10. * x, ['x'], ['y2']),
                  g=call(lambda y, x: 2. * y + 0. * x, ['y', 'x'], ['z']))
    late = Plan(other) + AddDoE(W('doe'), (X,), (W('z'),)) + PICK
    for p in (plan, late):
        Executable.prove(p.graph)
        assert dict(p.graph.within) == {SW: W('doe')}
        out = ran(p, {I: 1, All()(X): jnp.array([1., 2.])}, Vmap(), LaxSwitch())
        np.testing.assert_allclose(out[All()(W('z'))], [20., 40.])


# ================================================================ a drawing

def drawn():
    '''`a` feeds both arms, the second through a solve; `out` is read off `c`, beside.'''
    g = graph(f1=call(lambda t: t, ['t'], ['y1']), c=call(lambda x: x, ['x'], ['out']),
              f2=call(lambda u: u, ['u'], ['y2']), r=call(lambda u, t: u - t, ['u', 't'], ['r']),
              s=root('r', 'u'), a=call(lambda x: x, ['x'], ['t']))
    return PICK.apply(g)


def test_each_arm_is_ringed_apart_and_what_they_share_first():
    struct = xdsm_struct(drawn(), blocks=True)
    parts  = [(b['part'], b['steps'], b['depth']) for b in struct['blocks'] if b['ring'] == 'part']
    assert parts == [(f'{SW}: arms 0, 1', [str(W('a'))], 1), (f'{SW}: arm 0', [str(W('f1'))], 1),
                     (f'{SW}: arm 1', [str(W(n)) for n in ('s', 'r', 'f2')], 1)]
    assert [(b['type'], b['depth']) for b in struct['blocks'] if b['ring'] == 'solve'] == [
        ('switch', 0), ('root-find', 2)]
    keyed = [e['text'] for e in key_entries(struct, TERRACOTTA)]
    assert keyed == ['switch (one arm run)', *[k for k in keyed if 'root' in k], 'solved together',
                     'solved one level in', 'arm of a switch (one is run)']       # one, however many


def test_the_order_draws_each_arm_whole():
    assert [n for n in sequence(drawn()) if n != W('c')] == [
        SW, W('a'), W('f1'), W('s'), W('r'), W('f2')]


def test_every_picture_draws_the_arms():
    g = drawn()
    assert f'label="{SW}: arm 1"' in cx.to_dot(g, blocks=True)
    for svg in (cx.render_xdsm_svg(g, blocks=True), cx.render_matrix_svg(g)):
        assert 'arm of a switch' in svg
    assert cx.render_xdsm_svg(g, blocks=True).count('class="group group-part"') == 3
    assert 'arm of a switch' not in cx.render_xdsm_svg(g)               # rings are asked for


def test_a_page_picks_an_arm():
    '''Per node inside, the arms needing it, by its row in each picture; with no rings too.'''
    for view, struct in (('xdsm', xdsm_struct(drawn())), ('n2', matrix_struct(drawn()))):
        pick, = struct['picks']
        names = struct['steps'] if view == 'xdsm' else [str(n) for n in struct['nodes']]
        assert (pick['name'], pick['options']) == (str(SW), [f'0: {Y1}', f'1: {Y2}'])
        assert {names[i]: by for i, by in pick['needed'].items()} == {
            str(W(n)): by for n, by in (('a', [0, 1]), ('f1', [0]), ('s', [1]), ('r', [1]), ('f2', [1]))}


def test_blocks_are_drawn_as_one_box():
    '''A solve brings what is inside it, and what it computes for itself alone is left out;
    the graph itself, and the menu of its switch, stay.'''
    g   = drawn()
    out = coarsened(g, {W('box'): (W('s'), W('f2'))})
    assert set(out.nodes) == {SW, W('a'), W('f1'), W('c'), W('box')} and W('s') in g
    assert out[W('box')].owns == (Y2,)
    pick, = xdsm_struct(out)['picks']
    assert sorted(pick['needed'].values()) == [[0], [0, 1], [1]]
    with pytest.raises(KeyError):
        coarsened(g, {W('box'): (W('s'), W('nowhere'))})
    assert coarsened(g, {W('box'): (W('f1'), W('nowhere'))}, partly=True) == g


def test_an_n2_box_is_apart_from_the_one_around_it():
    '''The second arm ends where its switch does: two boxes, no edge of one on the other's.'''
    svg   = cx.render_matrix_svg(drawn())
    boxes = [tuple(map(float, b)) for b in re.findall(
        r'class="solve"[^>]* x="([\d.]+)" y="[\d.]+" width="([\d.]+)"', svg)]
    outer, (last, width) = boxes[0], boxes[3]
    assert len(boxes) == 5 and outer[0] < last and last + width < outer[0] + outer[1] - 0.5


def test_what_is_handed_on_is_written_as_what_it_copies():
    at = cx.flat.place
    g  = cx.flat.declare({'f': cx.flat.function('y1')(lambda x: x), 'h': cx.flat.function('y2')(lambda x: x)}).graph
    switch = AddSwitch(type(g.nodes[0])((*g.nodes[0].segments[:-1], *at('mode').segments)), at('i'),
                       {at('y'): (at('y1'), at('y2'))})
    svg = cx.render_xdsm_svg(switch.apply(g))
    assert 'arm(' not in svg and 'switch (one arm run)' in svg
