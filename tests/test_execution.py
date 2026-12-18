'''
`consumers/execution/`: a realised graph proved callable and run in plain Python, in a toy
place of plain strings -- no jax, no path, no pytree -- so both are shown generic in the
place.

The model is `test_realisation_run`'s, one implicit discipline exact to
`u = (k + sqrt(k^2 + 4k)) / 2` with `k = 1 + x`, and nested under an outer problem
finding the `x` that makes `f - t` vanish: one iteration of it a whole inner solve.
'''

from toy_places import Segmented
from cottax.core import Place
from cottax.core import Schedule
from proofs import recalled

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import pytest

from cottax.core import (
    ConditionalNode, FunctionalNode,  Graph, Enclosed, violations,
)
from cottax.core.valued import InputUnvalued, Valued, ValuedButComputed, WithValues, values_of, with_values
from cottax.core.frozen import OrderedMap
from cottax.core.conditional import Condition, Driven, DrivenNodes
from cottax.core.conditional import DriverFamily, PerCondition, PerUnknown, Role, Side
from cottax.consumers.execution import Runnable, run
from cottax.consumers.execution.walk import RunnableNodes
from cottax.consumers.execution.interface_types import Posed
from cottax.consumers.execution.refusals import (
    AnsweredUnlike, ImplementsAnother, NotADriverImplementation, NotCallable, NotSupported, ReturnedUnlike,
)
from cottax.consumers.execution.interface import DriverImplementation
from cottax.core.realisation import implemented, Realised, RealisedNodes, Unimplement
from cottax.consumers.execution import Drive
from cottax.relational import Eq, Relation, RelationalCondition, is_root_find
from graphs import driven as with_driver, interior, refusals
from cottax.core.refusal_kinds import PlaceUnknown


@dataclass(frozen=True)
class Word(Segmented):
    '''A place as a tuple of strings: the whole of `Place`.'''

    segments : tuple[str, ...]

    def __str__(self) -> str:
        return '.'.join(self.segments)


def W(s: str) -> Word:
    return Word(tuple(s.split('.')))


X, K, U, Y, R_U, F, T, G = map(W, ('x', 'k', 'u', 'y', 'r_u', 'f', 't', 'g'))
CLOSE, TARGET = W('DiscA.close'), W('target')


# ---------------------------------------------------------------- the family and its implementation

class Start(PerUnknown):
    '''Where each unknown starts.'''
    side = Side.IN

class Budget(PerCondition):
    '''How many steps the solve may take.'''
    side = Side.IN

class Steps(PerCondition):
    '''How many it took.'''
    side = Side.OUT

class History(PerCondition):
    '''Every gap met, in order.'''
    side = Side.OUT


class Newton(DriverFamily):
    '''The family: what it accepts, and its roles. The steps and the history are reported
    on request: asked for by placing them.'''
    accepts = staticmethod(is_root_find)
    requires = (Start, Budget)
    optional = (Steps, History)


class Bisection(DriverFamily):
    '''Another family.'''
    accepts = staticmethod(is_root_find)
    requires = (Start, Budget)
    optional = (Steps,)


class ScalarNewton(DriverImplementation):
    '''Scalar, finite differences, on the one condition held against zero -- the value
    at it is the gap, so this implementation reads no relation.'''

    family   = Newton
    supports = (Steps, History)

    def __call__(self, posed, context, data):
        (x,), (budget,) = data[Start], data[Budget]
        gaps = []
        def gap(x):
            gaps.append(r := posed.conditions((x,), context)[0])
            return r
        for step in range(budget):
            r = gap(x)
            if abs(r) < 1e-13:
                break
            h = 1e-7 * (abs(x) + 1.0)
            x -= r * h / (gap(x + h) - r)
        found = {Steps: (step,), History: (tuple(gaps),)}
        return (x,), {role: found[role] for role in posed.reports}


newton = ScalarNewton()


class Spy(DriverImplementation):
    '''`newton`, keeping what it was handed.'''

    family   = Newton
    supports = ScalarNewton.supports
    seen : list = field(default_factory=list, compare=False)

    def __call__(self, posed, context, data):
        self.seen.append((posed, context, dict(data)))
        return newton(posed, context, data)


class Returns(DriverImplementation):
    '''An implementation answering whatever `fn` makes of the conditions, the context and
    the data: reads nothing, and reports steps alone.'''

    family   = Newton
    supports = (Steps,)
    fn : Callable

    def __call__(self, posed, context, data):
        return self.fn(posed.conditions, context, data)


# ---------------------------------------------------------------- the model

def call(reads, owns, fn) -> 'FunctionalNode':
    return implemented(FunctionalNode(tuple(reads), tuple(owns)), fn)


def places(problem: Word, unknown: Word, optional_chosen=(Steps,)) -> OrderedMap:
    '''Where the driver's data and the roles `optional_chosen` names sit: `AssignDriver`'s last field, an
    asked role at its namespace.'''
    return OrderedMap({Start: (W(f'^start.{unknown}'),), Budget: (W(f'^budget.{problem}'),),
                       **{role: (W(f'^{role.__name__.lower()}.{problem}'),) for role in optional_chosen}})


def driven(problem: Word, condition, implementation=newton, driver=Newton, optional_chosen=(Steps,)
           ) -> 'ConditionalNode':
    (unknown,) = condition.owns_inside
    return implemented(with_driver(ConditionalNode(condition), driver, places(problem, unknown, optional_chosen)),
                             implementation)


def definitions(close=newton) -> OrderedMap:
    return OrderedMap({
        W('Mesh')     : call([X],       [K],   lambda x: 1.0 + x),
        W('DiscA')    : call([U, K, Y], [R_U], lambda u, k, y: u * u - k * y),
        CLOSE         : driven(CLOSE, RelationalCondition((Relation(R_U, None, Eq),), (), (U,), ()),
                               close),
        W('DiscB')    : call([U],       [Y],   lambda u: 1.0 + u),
        W('Objective'): call([U, Y],    [F],   lambda u, y: u + y),
    })


def flat(changes=OrderedMap()) -> Runnable:
    graph = Graph(definitions() | changes, {})
    Runnable.prove(graph)
    return graph


def nested() -> Runnable:
    outer = driven(TARGET, RelationalCondition((Relation(G, None, Eq),), (), (X,), ()))
    aim   = call([F, T], [G], lambda f, t: f - t)
    graph = Graph(definitions() | {W('Aim'): aim,
                                                                     TARGET: outer},
                                      {CLOSE: TARGET})
    Runnable.prove(graph)
    return graph


def exact_u(x: float) -> float:
    k = 1.0 + x
    return (k + math.sqrt(k * k + 4.0 * k)) / 2.0


INNER = {W('^start.u'): 1.0, W('^budget.DiscA.close'): 50}


def ran(graph, **values):
    return run(with_values(graph, OrderedMap({X: 1.0, **INNER} | {W(k): v for k, v in values.items()})))


# ---------------------------------------------------------------- the run

def test_a_run_computes_every_place_and_the_report_lands_at_its_place():
    out = ran(flat())
    assert isinstance(out, OrderedMap)
    assert math.isclose(out[U], exact_u(1.0), rel_tol=1e-12)
    assert out[F] == out[U] + out[Y] and out[X] == 1.0
    assert 0 < out[W('^steps.DiscA.close')] < 50


def test_the_data_arrives_one_tuple_per_role_and_the_conditions_as_values():
    spy = Spy()
    graph = Graph(definitions(close=spy), {})
    Runnable.prove(graph)
    run(with_values(graph, {X: 1.0, W('^start.u'): 2.0, W('^budget.DiscA.close'): 7}))
    posed, context, data = spy.seen[0]
    assert posed.condition == (graph[CLOSE]).condition and posed.reports == (Steps,)
    assert not isinstance(posed.condition, ConditionalNode)   # what the values mean, nothing of the graph
    assert data == {Start: (2.0,), Budget: (7,)}
    step = next(s for s in Schedule.of(graph).steps if isinstance(s, Enclosed))
    assert posed.interior == step.interior.graph
    assert posed.context_places == (K,) and context == (2.0,)
    assert posed.conditions((2.0,), context) == (2.0 * 2.0 - 2.0 * 3.0,)
    with pytest.raises(ValueError):
        posed.conditions((2.0, 3.0), context)
    with pytest.raises(ValueError):
        posed.conditions((2.0,), ())


def test_what_is_posed_holds_no_value_and_one_serves_every_context():
    '''Places and a graph: it hashes, compares by value, and the context is an argument.
    A graph hashes when its mappings do, so this one is built of `OrderedMap`s.'''
    spy = Spy()
    graph = Graph(definitions(close=spy),
                                       {})
    Runnable.prove(graph)
    for x in (1.0, 2.0):
        run(with_values(graph, {X: x, W('^start.u'): 1.0, W('^budget.DiscA.close'): 50}))
    (first, one, _), (second, two, _) = spy.seen
    assert first == second and hash(first) == hash(second) and one != two
    assert first.conditions((2.0,), two) == second.conditions((2.0,), two)


def test_one_iteration_of_the_outer_problem_is_a_whole_solve_of_the_inner():
    out = run(with_values(nested(), {T: 5.0, W('^start.x'): 0.0,
                                                    W('^budget.target'): 50, **INNER}))
    assert math.isclose(out[F], 5.0, rel_tol=1e-9)
    assert math.isclose(out[X], 1.0 / 3.0, rel_tol=1e-6)
    assert math.isclose(out[U], exact_u(out[X]), rel_tol=1e-9)


def test_the_inputs_are_exactly_what_nothing_owns():
    '''Core's refusals: a value at what a node computes or at no place, as it is given; an input
    left without one, as it is run.'''
    graph = flat()
    for at, kind in ((U, ValuedButComputed), (W('x2'), PlaceUnknown)):
        assert [type(v) for v in refusals(WithValues({at: 3.0}), graph)] == [kind]
    assert [type(v) for v in violations(run, with_values(graph, {X: 1.0}))] == [InputUnvalued]
    with pytest.raises(KeyError, match='carry no value'):
        run(graph)


def test_a_run_leaves_the_graph_and_its_values_as_they_were():
    given    = {T: 5.0, W('^start.x'): 0.0, W('^budget.target'): 50, **INNER}
    carrying = with_values(nested(), given)
    assert run(carrying)[T] == 5.0 and dict(values_of(carrying)) == given


def test_no_value_on_the_graph_reaches_a_backend():
    '''A backend's problem is static: an interior carrying a value would be no cache key.'''
    spy   = Spy()
    given = {X: 1.0, **INNER}
    run(with_values(Graph(definitions(close=spy), {}), given))
    ((posed, *_),) = spy.seen
    assert posed.interior.places == OrderedMap()
    hash(posed)


def test_a_run_proves_the_graph_callable_itself():
    '''A run asks of the graph what it needs: a graph proved only to a lower level runs once
    it is callable, the proof remembered on it, and one that is not is refused by name,
    before anything runs.'''
    graph = with_values(Graph(definitions(), {}), {X: 1.0, **INNER})
    Realised.prove(graph)
    assert not recalled(graph, Runnable)
    run(graph)
    assert recalled(graph, Runnable)
    bad = Graph(definitions() | {W('b'): implemented(
        FunctionalNode((X,), (W('extra'),)), 'not callable')}, {})
    assert NotCallable in [type(v) for v in violations(run, with_values(bad, {X: 1.0, **INNER}))]


def test_what_a_run_proves_is_read_off_it():
    """Declared with the function, not inside it: a run proves the graph callable, a trace
    the same, and the steps are of a graph proved executable."""
    from cottax.core import Executable, Schedule
    from cottax.consumers.execution.engines.jax import Traced
    assert run.checks == (Runnable.check, Valued.check) == Traced.checks[:2]
    assert Schedule.checks == (Executable.check,)


def test_what_comes_back_is_counted():
    '''A function's miscount is refused naming the node; so is a backend's, a report
    left out raising where it binds. Nothing binds short.'''
    with pytest.raises(ValueError) as refused:
        ran(flat({W('DiscB'): call([U], [Y, W('z')], lambda u: 1.0 + u)}))
    assert refused.value.args[0] == ReturnedUnlike(W('DiscB'), 2, (Y, W('z')), 'one float').message
    for close, error, got in ((lambda c, x, d: ((1.0, 2.0), {Steps: (1,)}), ValueError, '2 values'),
                              (lambda c, x, d: (1.0, {Steps: (1,)}), ValueError, 'one float'),
                              (lambda c, x, d: ((1.0,), {}), KeyError, None)):
        graph = Graph(definitions(close=Returns(close)),
                                           {})
        Runnable.prove(graph)
        with pytest.raises(error) as refused:
            ran(graph)
        if got is not None:
            assert refused.value.args[0] == AnsweredUnlike(CLOSE, 'Returns', 1, (U,), got).message


# ---------------------------------------------------------------- an inside with no one value

class Sampled(Condition):
    '''`x` inside, once per row of the table `xs` read outside; `y` read back per row into the
    table `ys` owned outside.'''
    owns_inside   : tuple
    reads_inside  : tuple
    reads_outside : tuple
    owns_outside  : tuple
    inside_readable_outside = False

    def relabel(self, renaming):
        raise NotImplementedError


class Mapped(DriverFamily):
    accepts  = staticmethod(lambda condition: isinstance(condition, Sampled))
    requires = ()
    optional = (Steps,)


class Rows(DriverImplementation):
    '''One call of the conditions per row.'''
    family   = Mapped
    supports = (Steps,)

    def __call__(self, posed, context, data):
        (xs,) = posed.fixed(posed.condition.reads_outside, context)
        ys = tuple(posed.conditions((x,), context)[0] for x in xs)
        return (ys,), {role: (len(xs),) for role in posed.reports}


def mapped(inner: OrderedMap, reads: Word, implementation=None) -> Graph:
    '''`inner`, with `X` sampled over the table `xs` and `reads` gathered in `ys`, which `After`
    sums.'''
    table = W('Table')
    condition = Sampled((X,), (reads,), (W('xs'),), (W('ys'),))
    node = with_driver(ConditionalNode(condition), Mapped, OrderedMap({Steps: (W('rows'),)}))
    return Graph(OrderedMap({**inner, table: implemented(node, implementation or Rows()),
                             W('After'): call([W('ys')], [W('total')], sum)}),
                 {CLOSE: table} if CLOSE in inner else {})


def test_an_inside_not_readable_is_left_out_and_what_is_owned_outside_is_written():
    '''One interior run per row and none after; nothing inside is in the result.'''
    seen = []
    inner = OrderedMap({W('Twice'): call([X], [Y], lambda x: seen.append(x) or 2.0 * x)})
    out = run(with_values(mapped(inner, Y), OrderedMap({W('xs'): (1.0, 2.0, 3.0)})))
    assert dict(out) == {W('xs'): (1.0, 2.0, 3.0), W('ys'): (2.0, 4.0, 6.0), W('rows'): 3,
                         W('total'): 12.0}
    assert seen == [1.0, 2.0, 3.0]


def test_a_solve_inside_a_map_is_solved_per_row():
    out = run(with_values(mapped(definitions(), F),
                              OrderedMap({W('xs'): (1.0, 2.0), **INNER, W('^start.u'): 5.0})))
    assert out[W('ys')] == pytest.approx(tuple(2.0 * exact_u(x) + 1.0 for x in (1.0, 2.0)))
    assert U not in out and W('^steps.DiscA.close') not in out


def test_a_map_answers_at_what_it_owns_outside_alone():
    class Short(Rows):
        def __call__(self, posed, context, data):
            return (1.0, 2.0), {Steps: (0,)}
    graph = mapped(OrderedMap({W('Twice'): call([X], [Y], lambda x: 2.0 * x)}), Y, Short())
    with pytest.raises(ValueError) as refused:
        run(with_values(graph, OrderedMap({W('xs'): (1.0,)})))
    assert refused.value.args[0] == AnsweredUnlike(W('Table'), 'Short', 1, (W('ys'),), '2 values').message


# ---------------------------------------------------------------- the proof

def test_a_nested_solve_holds_the_same_proof_at_every_depth():
    '''What holds of each node of the whole holds of each node of every interior: asked of
    an interior, at every depth, the node groups pass.'''
    graph = nested()
    outer, = [s for s in Schedule.of(graph).steps if isinstance(s, Enclosed)]
    inner, = [s for s in outer.interior.steps if isinstance(s, Enclosed)]
    assert (outer.encloser, inner.encloser) == (TARGET, CLOSE)
    for level in (DrivenNodes, RealisedNodes, RunnableNodes):
        level.prove(outer.interior)
        level.prove(inner.interior)


# ---------------------------------------------------------------- what the proof refuses

@dataclass(frozen=True)
class RepoRef:
    '''A description of what runs a node: drawn, rewritten, proved, and not called here.'''
    url : str


def kinds(graph: Graph) -> list[type]:
    return [type(x) for x in Runnable.check(graph)]


def test_a_description_is_refused_a_call():
    changed = definitions() | {W('Mesh'): call([X], [K], RepoRef('git://mesh'))}
    assert kinds(Graph(changed, {})) == [NotCallable]


class Tolerance(PerCondition):
    '''A role `Newton` does not name.'''
    side = Side.IN


class Bisects(DriverImplementation):
    '''Serves `Bisection`, not `Newton`.'''
    family   = Bisection
    supports = (Steps,)

    def __call__(self, posed, context, data):
        raise AssertionError('refused before it runs')


def test_a_driven_node_runs_by_an_implementation_of_its_own_driver():
    '''A bare callable says nothing of what it serves, a backend of another family answers
    something else, and one of this family may not support the optional roles this driver uses: each
    refused before anything runs. Data the family takes it may leave unread (`Returns`).'''
    condition = (definitions()[CLOSE]).condition
    for node, refused in ((driven(CLOSE, condition, lambda d, c, x: None), NotADriverImplementation),
                          (driven(CLOSE, condition, Bisects()), ImplementsAnother),
                          (driven(CLOSE, condition, Returns(print), optional_chosen=(Steps, History)),
                           NotSupported)):
        changed = definitions() | {CLOSE: node}
        assert kinds(Graph(changed, {})) == [refused]


class Tolerated(DriverFamily):
    '''`Newton`, which may also be handed a `Tolerance`.'''
    accepts = staticmethod(is_root_find)
    requires = (Start, Budget)
    optional = (Tolerance, Steps)


class Reads(DriverImplementation):
    '''Reads a `Tolerance` where one is placed.'''
    family   = Tolerated
    supports = (Tolerance, Steps)
    seen : list = field(default_factory=list, compare=False)

    def __call__(self, posed, context, data):
        self.seen.append(data.get(Tolerance))
        return newton(posed, context, data)


class Skips(DriverImplementation):
    '''Never reads one.'''
    family   = Tolerated
    supports = (Steps,)

    def __call__(self, posed, context, data):
        return newton(posed, context, data)


def test_optional_data_placed_is_read_or_refused_and_never_dropped():
    '''Data the family takes may go unread (a solver starting itself). Optional data is
    there because it was asked for: a backend not supporting it is refused, where one without
    it placed runs as before.'''
    condition = (definitions()[CLOSE]).condition
    data = places(CLOSE, U)
    tolerant = OrderedMap({**data, Tolerance: (W('^tolerance.DiscA.close'),)})
    on = lambda d, implementation: definitions() | {
        CLOSE: implemented(with_driver(ConditionalNode(condition), Tolerated, d), implementation)}
    assert kinds(Graph(on(tolerant, Skips()), {})) == [NotSupported]
    assert kinds(Graph(on(data, Skips()), {})) == []
    reads = Reads()
    graph = Graph(on(tolerant, reads), {})
    Runnable.prove(graph)
    ran(graph, **{'^tolerance.DiscA.close': 1e-9})
    assert reads.seen == [(1e-9,)]


class Gaps(PerCondition):
    '''Every gap met, judged against a `Tolerance`: a report bringing the data it needs.'''
    side, needs = Side.OUT, (Tolerance,)


class Gathered(DriverFamily):
    '''May take a `Tolerance` on its own, and needs one with `Gaps` asked.'''
    accepts = staticmethod(is_root_find)
    requires = (Start, Budget)
    optional = (Tolerance, Gaps)


class Gathers(DriverImplementation):
    '''Makes the gaps, and so reads the tolerance they are judged against.'''
    family   = Gathered
    supports = (Tolerance, Gaps)

    def __call__(self, posed, context, data):
        return newton(posed, context, data)


def test_a_backend_supporting_a_report_supports_what_it_needs():
    '''A role both optional and needed by a report: chosen with the report or alone, the
    backend reads it; one supporting the report without it is refused as its class is made.'''
    condition = (definitions()[CLOSE]).condition
    data = places(CLOSE, U, optional_chosen=())
    tolerance = {Tolerance: (W('^tolerance.DiscA.close'),)}
    gaps      = {Gaps: (W('^gaps.DiscA.close'),)}
    on = lambda d: definitions() | {
        CLOSE: implemented(with_driver(ConditionalNode(condition), Gathered, d), Gathers())}
    assert kinds(Graph(on(OrderedMap({**data, **tolerance, **gaps})), {})) == []
    assert kinds(Graph(on(OrderedMap({**data, **tolerance})), {})) == []
    with pytest.raises(TypeError, match=r"needing \('Tolerance',\)"):
        class Blind(Gathers):
            supports = (Gaps,)


# ---------------------------------------------------------------- choosing and changing drivers

def test_a_driven_node_is_implemented_by_the_first_backend_of_its_family():
    '''`Drive` picks what serves the node's own family, whatever comes first in the list, and
    chooses again on what the graph holds: an implemented node is left alone.'''
    bare = Unimplement((CLOSE,)).apply(flat())
    op   = Drive((Bisects(), newton))
    (implement,) = op._ops(bare)
    assert implement.values == OrderedMap({CLOSE: newton})
    assert math.isclose(ran(op.apply(bare))[U], exact_u(1.0), rel_tol=1e-12)
    assert op._ops(flat()) == ()


def test_a_report_the_driver_asks_for_lands_and_one_it_does_not_is_not_made():
    condition = (definitions()[CLOSE]).condition
    out = ran(flat({CLOSE: driven(CLOSE, condition, newton, optional_chosen=(Steps, History))}))
    assert len(out[W('^history.DiscA.close')]) > out[W('^steps.DiscA.close')] > 0
    assert W('^history.DiscA.close') not in ran(flat())


def test_an_implementation_runs_against_a_problem_posed_by_hand():
    '''`u^2 - k` with `k` in the context: an interior of one node, and no run.'''
    condition = (definitions()[CLOSE]).condition
    square    = interior([U, K], [R_U], lambda u, k: u * u - k)
    (u,), reports = newton(Posed(condition, (Steps, History), square), (4.0,),
                           {Start: (1.0,), Budget: (50,)})
    assert math.isclose(u, 2.0, rel_tol=1e-12)
    assert reports[History][0][0] == 1.0 - 4.0 and len(reports[History][0]) > reports[Steps][0]


def test_a_backend_wanting_some_of_the_conditions_runs_only_what_they_need():
    '''Two conditions, each through a node of its own, the second through a whole solve beside
    a node nothing wanted needs.'''
    ran = []
    def counted(name, reads, owns, fn):
        return implemented(FunctionalNode(tuple(map(W, reads)), tuple(map(W, owns))),
                           lambda *a: (ran.append(name), fn(*a))[1])
    solve = with_driver(ConditionalNode(RelationalCondition((Relation(W('r'), None, Eq),), (), (W('v'),), ())),
                        Newton, OrderedMap({Start: (W('v0'),), Budget: (W('n'),)}))
    inside = Graph({W('A'): counted('A', ['x'], ['a'], lambda x: 2.0 * x),
                    W('R'): counted('R', ['v', 'x'], ['r'], lambda v, x: v * v - x),
                    W('S'): implemented(solve, newton),
                    W('B'): counted('B', ['v', 'k'], ['b'], lambda v, k: v + k),
                    W('C'): counted('C', ['b'], ['c'], lambda b: b)})
    asked = RelationalCondition((Relation(W('a'), None, Eq), Relation(W('b'), None, Eq),
                                 Relation(W('k'), None, Eq)), (), (X,), ())
    posed   = Posed(asked, (), inside)
    values  = {W('k'): 1.0, W('v0'): 1.0, W('n'): 50}
    context = tuple(values[p] for p in posed.context_places)
    every   = dict(zip(asked.reads, posed.conditions((9.0,), context), strict=True))
    assert set(ran) == {'A', 'R', 'B', 'C'} and math.isclose(every[W('b')], 4.0)
    for wanted, needs in (((W('a'),), {'A'}), ((W('b'),), {'R', 'B'}), ((W('k'),), set()), ((), set()),
                          ((W('b'), W('a')), {'A', 'R', 'B'})):
        ran.clear()
        assert posed.conditions((9.0,), context, wanted) == tuple(every[p] for p in wanted)
        assert set(ran) == needs


# ---------------------------------------------------------------- what a backend supports

def test_a_backend_supports_only_what_its_family_lists_as_optional():
    with pytest.raises(TypeError, match='does not list as optional'):
        class Wrong(ScalarNewton):
            supports = (Tolerance,)
