'''
`Executable`: the proof between a graph and a run -- a graph executable at every depth.

Names are built by hand from key entries, as everywhere below the declaration surface.
'''

from cottax.core import Nesting
from cottax.core import Rules, per_node_check, Schedule, Dependencies
from proofs import recalled

import pytest
from jax.tree_util import GetAttrKey

from cottax.core import maths as core
from cottax.relational import Min, Objective
from cottax.core.maths.executable import Executable
from cottax.core.conditional import AssignDriver, Driver, DriverChoice
from cottax.core.conditional import DriverFamily
from cottax.consumers.execution import Runnable, run
from cottax.consumers.execution.interface import DriverImplementation
from cottax.core.realisation import Implement, implemented, is_implemented
from cottax.consumers.execution import Drive
from cottax.consumers.visualization.sequencing import Run, Solve, entries
from cottax.consumers.visualization.kinds import problem_type_of
from cottax.core.plan import Nest, Plan
from cottax.core.frozen import OrderedMap
from cottax.relational import (
    Eq, Le, Relation, RelationalCondition, is_fixed_point, is_root_find,
)
from cottax.consumers.architectures import Combine
from cottax.pytree.path import NodePath, VarPath
from cottax.core import Condition, FunctionalNode, AbstractConditionalNode
import purposes
from graphs import graph_of
from cottax.core.maths.graph import Graph
from cottax.consumers.execution import GraphWithValues

HAT, PROBLEM = purposes.Copy(), purposes.Solve()


def V(*keys) -> VarPath:
    return VarPath(tuple(GetAttrKey(k) for k in keys))


def N(*keys) -> NodePath:
    return NodePath(tuple(GetAttrKey(k) for k in keys))


def call(reads, owns, fn=lambda *a: None):
    return implemented(
        FunctionalNode(reads=tuple(V(r) for r in reads), owns=tuple(V(o) for o in owns)), fn)


def problem(reads, owns):
    '''A root find: one relation per condition, each against zero.'''
    return RelationalCondition(tuple(Relation(V(r), None, Eq) for r in reads),
                               (), tuple(V(o) for o in owns), ())


def fixed_point(conditions, unknowns):
    '''`u = g(u)` per pair, in the order given.'''
    return RelationalCondition(
        tuple(Relation(V(u), V(c), Eq) for u, c in zip(unknowns, conditions)),
        (), tuple(V(u) for u in unknowns), ())


def names(paths):
    return [p.spelling for p in paths]


def blocks(g):
    '''Each entry's nodes, spelt.'''
    return [names(e.nodes) for e in entries(g)]


@pytest.fixture
def sellar():
    '''`d1` and `d2` are coupled, closed by the fixed point `mda` on `y2`; `obj` and
    `con` hang off them. A blocking is executable by construction, so the cycle carries
    its problem.'''
    return graph_of(OrderedMap({
        N('z')  : call([], ['z']),
        N('d1') : call(['z', 'hy2'], ['y1']),
        N('d2') : call(['z', 'y1'], ['y2']),
        N('mda'): fixed_point(['y2'], ['hy2']),
        N('obj'): call(['z', 'y1', 'y2'], ['f']),
        N('con'): call(['y1'], ['c']),
    }))


@pytest.fixture
def uncut():
    '''`d1` and `d2` coupled with no problem declared: a graph no blocking exists for.'''
    return graph_of(OrderedMap({
        N('z')  : call([], ['z']),
        N('d1') : call(['z', 'y2'], ['y1']),
        N('d2') : call(['z', 'y1'], ['y2']),
        N('obj'): call(['z', 'y1', 'y2'], ['f']),
        N('con'): call(['y1'], ['c']),
    }))


@pytest.fixture
def two_solves():
    '''Two coupled pairs in sequence, with a glue node between them.'''
    return graph_of(OrderedMap({
        N('a1')  : call(['x', 'ha2'], ['a1']),
        N('a2')  : call(['a1'],       ['a2']),
        N('pa')  : fixed_point(['a2'], ['ha2']),
        N('glue'): call(['a1'],       ['g']),
        N('b1')  : call(['g', 'hb2'], ['b1']),
        N('b2')  : call(['b1'],       ['b2']),
        N('pb')  : fixed_point(['b2'], ['hb2']),
    }))


# ---------------------------------------------------------------- the default

def test_the_entries_are_the_components(sellar):
    assert blocks(sellar) == blocks(sellar) == [
        ['.z'], ['.d1', '.d2', '.mda'], ['.obj'], ['.con'],
    ]


# ---------------------------------------------------------------- the steps

def every_interior(graph):
    '''Every interior at every depth, top first.'''
    for step in Schedule.of(graph).steps:
        if isinstance(step, core.Enclosed):
            yield step.interior.graph
            yield from every_interior(step.interior.graph)


def test_the_steps_are_a_run_per_node_and_a_solve_per_cycle(sellar):
    found = Schedule.of(sellar).steps
    assert [type(s) for s in found] == [core.Run, core.Enclosed, core.Run, core.Run]
    assert [s.node for s in found if isinstance(s, core.Run)] == [N('z'), N('obj'), N('con')]
    solve = found[1]
    assert solve.encloser == N('mda')
    assert solve.interior.graph.nodes == (N('d1'), N('d2'))
    assert [type(s) for s in solve.interior.steps] == [core.Run, core.Run]


def test_a_drive_holds_its_interiors_schedule_the_one_view_of_it(sellar):
    '''The schedule is a tree: an `Enclosed`'s interior is `Schedule.of` the interior graph,
    the same view, and the step compares and hashes by it (by graph).'''
    solve = Schedule.of(sellar).steps[1]
    assert solve.interior is Schedule.of(solve.interior.graph)
    again = Schedule.of(Graph(sellar.definitions, sellar.within)).steps[1]
    assert again == solve and hash(again) == hash(solve)


def test_a_nested_problem_is_a_solve_inside_the_interior(mdf):
    solve, = Schedule.of((Plan(mdf) + Nest(MDA, N('opt'))).graph).steps
    assert solve.encloser == N('opt')
    inner = [s for s in solve.interior.steps if isinstance(s, core.Enclosed)]
    assert [s.encloser for s in inner] == [MDA]
    assert [s.node for s in inner[0].interior.steps] == [N('D1'), N('D2')]


def test_every_interior_at_every_depth_is_proved_executable_and_holds_nothing_else(
        sellar, two_solves, mdf):
    '''Every interior is proved executable. Nothing else proved of the whole is copied to
    it: an interior is a value of its own, and what holds of each node of the whole is asked
    of it -- and holds -- where it is needed.'''
    class Each(Rules):
        rules = (per_node_check(lambda name, node: iter(())),)

    class Stronger(Executable, Each):
        pass
    each, stronger = Each, Stronger
    mda, = [n for n in tuple(mdf.definitions_of(AbstractConditionalNode)) if n != N('opt')]
    for graph in (sellar, two_solves, (Plan(mdf) + Nest(mda, N('opt'))).graph,
                  (Plan(mdf) + Nest(N('opt'), mda)).graph):
        stronger.prove(graph)
        interiors = list(every_interior(graph))
        assert interiors and all(recalled(i, Executable) and not recalled(i, each)
                                 for i in interiors)
        for i in interiors:
            each.prove(i)


# ---------------------------------------------------------------- into a run

@pytest.fixture
def two_problems():
    '''Two independent root-finds and an objective reading both.'''
    return graph_of(OrderedMap({
        N('fa')  : call(['ua'], ['ra'], lambda u: u - 1.0),
        N('ha')  : problem(['ra'], ['ua']),
        N('fb')  : call(['ub'], ['rb'], lambda u: u - 2.0),
        N('hb')  : problem(['rb'], ['ub']),
        N('obj') : call(['ua', 'ub'], ['f'], lambda a, b: a + b),
    }))


class SelfStarting(DriverFamily):
    '''A root find taking no data: the start is the algorithm's own business, so a run
    below needs nothing supplied.'''
    accepts = staticmethod(is_root_find)
    requires = ()


class Subtract(DriverImplementation):
    '''`r' = 1` for every body below, so plain subtraction converges.'''
    family = SelfStarting

    def __call__(self, posed, context, data):
        u = (0.0,) * len(posed.condition.owns_inside)
        for _ in range(64):
            r = posed.conditions(u, context)
            u = tuple(ui - ri for ui, ri in zip(u, r))
        return u, {}


def solving(problem, family=SelfStarting) -> AssignDriver:
    '''`family` on `problem`, taking no data and reporting nothing.'''
    return AssignDriver(problem, DriverChoice(family))


def driven(graph, *ops, implementations=(Subtract(),)) -> Graph:
    '''
    The graph these ops leave, every driven node then implemented by its family. A driver is part
    of the problem it answers, so an algorithm is chosen with `AssignDriver` and recorded in
    `Plan.ops` like every other modelling decision -- a run is handed no drivers at all.
    '''
    plan = Plan(graph)
    for op in ops:
        plan = plan + op
    if any(not is_implemented(plan.graph[n]) for n in tuple(plan.graph.definitions_of(AbstractConditionalNode))):
        plan = plan + Drive(implementations)
    return plan.graph


def ran(graph) -> OrderedMap:
    return run(GraphWithValues(graph, {}))


def test_combining_the_problems_is_the_merged_block(two_problems):
    '''The blocking follows the rewrite: one problem, so one component, and one `Enclosed`
    over both unknowns.'''
    op = Combine(PROBLEM(N('mda')), (N('ha'), N('hb')), RelationalCondition)
    graph = driven(two_problems, op, solving(op.at))
    Runnable.prove(graph)

    solve, run_ = Schedule.of(graph).steps
    assert isinstance(solve, core.Enclosed) and isinstance(run_, core.Run)
    assert names(graph[solve.encloser].owns_inside) == ['.ua', '.ub']
    assert ran(graph)[V('f')] == pytest.approx(3.0)


def test_the_finer_blocking_is_two_solves(two_problems):
    graph = driven(two_problems, solving(N('ha')), solving(N('hb')))
    Runnable.prove(graph)
    assert [type(s).__name__ for s in Schedule.of(graph).steps] == ['Enclosed', 'Enclosed', 'Run']
    assert Schedule.of(graph).steps is Schedule.of(graph).steps                               # derived once
    assert ran(graph)[V('f')] == pytest.approx(3.0)


def test_the_driver_rides_on_the_problem_through_a_re_blocking(two_problems):
    '''A rewrite re-blocks constantly, and a driver is part of the node it answers --
    so there is nothing to resolve onto the new blocks and no position to go stale.'''
    graph  = driven(two_problems, solving(N('ha')), solving(N('hb')))
    graph  = graph_of(OrderedMap({**dict(graph.definitions.items()),
                            N('post'): call(['f'], ['g'], lambda f: 2 * f)}), graph.within)

    Runnable.prove(graph)
    assert len(Schedule.of(graph).steps) == 4
    assert ran(graph)[V('g')] == pytest.approx(6.0)


# ------------------------------------------------------- one block, one problem type

def test_a_driver_may_answer_a_whole_family(two_problems):
    class Any_(DriverFamily):
        accepts = staticmethod(lambda node: True)
        requires = ()

    class AnySubtract(DriverImplementation):
        family = Any_

        def __call__(self, posed, context, data):
            return Subtract()(posed, context, data)

    graph = driven(two_problems, solving(N('ha'), Any_), solving(N('hb'), Any_),
                   implementations=(AnySubtract(),))
    assert ran(graph)[V('f')] == pytest.approx(3.0)


def test_a_block_of_two_problems_is_refused():
    '''An optimisation around a root-find in one block: the conditions would reach the
    driver as one flat list. `Combine` them, or nest one in the other.'''
    g = graph_of(OrderedMap({
        N('f')  : call(['u', 'd'], ['r'], lambda u, d: u - d),
        N('h')  : problem(['r'], ['u']),
        N('c')  : call(['u'], ['obj'], lambda u: u),
        N('opt'): RelationalCondition((), (Objective(V('obj'), Min),), (V('d'),), ()),
    }))
    with pytest.raises(ValueError, match='several outermost enclosers'):
        Runnable.prove(g)


@pytest.fixture
def coupled_problems():
    '''Two `RootFind`s coupled through their bodies, so one SCC holds both.'''
    return graph_of(OrderedMap({
        N('fa'): call(['ua', 'ub'], ['ra'], lambda a, b: a - b),
        N('ha'): problem(['ra'], ['ua']),
        N('fb'): call(['ua', 'ub'], ['rb'], lambda a, b: b - a - 1.0),
        N('hb'): problem(['rb'], ['ub']),
    }))


def test_two_problems_of_one_type_are_refused_too(coupled_problems):
    '''Same type is no less a decision: solving both with one driver is `Combine`, and
    used to happen silently because the unknowns simply concatenated.'''
    with pytest.raises(ValueError, match='several outermost enclosers'):
        Executable.prove(coupled_problems)


def test_combining_them_is_how_that_is_said(coupled_problems):
    op    = Combine(PROBLEM(N('mda')), (N('ha'), N('hb')), RelationalCondition)
    graph = driven(coupled_problems, op, solving(op.at))
    Runnable.prove(graph)
    solve, = Schedule.of(graph).steps
    assert names(graph[solve.encloser].owns_inside) == ['.ua', '.ub']
    assert solve.encloser == op.at and problem_type_of(graph[solve.encloser]) == 'root-find'


# ---------------------------------------------------------------- the blocking's own view

def test_the_subgraphs_are_one_pass_over_the_parent(two_problems):
    '''
    The blocks partition the nodes, so all of the subgraphs together *are* the parent's
    bindings redistributed -- one walk, in parent order, bucketed by `index`. Asking
    `Graph.subgraph` per block was O(V) each and quadratic over the blocking.

    What is pinned here is the result, not the implementation: every block a graph of its
    own, in the parent's order, and their nodes partitioning the parent's exactly.
    '''
    subs = [e.subgraph for e in entries(two_problems)]

    assert [s.nodes for s in subs] == list(Dependencies.of(two_problems).components)
    assert [n for s in subs for n in s.nodes] == sorted(
        (n for s in subs for n in s.nodes), key=two_problems.nodes.index)
    assert {n for s in subs for n in s.nodes} == set(two_problems.nodes)


def test_a_driven_block_still_says_what_makes_its_answer_right(two_problems):
    '''The problem is what makes each block right, and the driver is only *how*
    -- so the shape is read off the problem's own relations, which a driver being a
    field beside them leaves exactly where they were.'''
    graph = driven(two_problems, solving(N('ha')))
    Executable.prove(graph)
    assert problem_type_of(graph[N('ha')]) == 'root-find'
    part = graph.subgraph([N('fa'), N('ha')])
    Executable.prove(part)
    assert [e.problem for e in entries(part)] == [N('ha')]
    assert is_root_find((graph[N('ha')]).condition)


def test_a_blocking_is_executable_by_construction(uncut):
    '''`d1` and `d2` are a cycle with no problem in it. It partitions and it orders, but
    there is no answer to what makes its answer right -- so no `Executable` exists for it,
    and the refusal is at construction rather than when a run is built. A drawing
    still rings it, walking `entries(graph)`.'''
    with pytest.raises(ValueError, match='has no encloser'):
        Executable.prove(uncut)


def test_a_block_still_cyclic_without_its_problem_is_not_drivable():
    '''The trap counting problems used to miss: one problem is declared, so counting them
    said `RootFind` -- but the bodies alone are still a cycle, so no condition map can
    be built and no driver could have answered it.'''
    g = graph_of(OrderedMap({
        N('a') : call(['ua', 'b'], ['ra'], lambda u, b: u - b),
        N('b') : call(['ra'],      ['b'],  lambda r: r),        # closes back on `a`
        N('ha'): problem(['ra'], ['ua']),
    }))
    with pytest.raises(ValueError, match=r'inside .*\.ha.*still cyclic with no encloser'):
        Executable.prove(g)


# ---------------------------------------------------------------- nesting: derived

def test_entries_are_runs_and_flat_solves_where_nothing_is_nested(two_problems):
    '''One entry per component, parallel to `components`. A
    flat blocking is the no-nesting case, not a different shape: a component nobody
    answers is a `Run`, and a `Solve` with nothing nested iterates its body, whose
    entries are runs.'''
    g = two_problems
    assert len(entries(g)) == len(Dependencies.of(g).components)
    assert [[x.nodes for x in entries(e.interior)] if isinstance(e, Solve) else None for e in entries(g)] == [
        [(n,) for n in e.nodes if n != e.problem] if isinstance(e, Solve) else None
        for e in entries(g)]


# ---------------------------------------------------------------- nesting: the invariant

MDA = purposes.Solve()(N('y2'))     # the problem `FixedPointCut` mints below


@pytest.fixture
def mdf():
    '''Sellar under MDF, with the MDA cut so that it declares a problem of its own.

    One SCC holding two problems: the optimiser and the MDA. Which is outer cannot be
    read off the *structure* -- dropping either leaves something drivable -- so it is
    the case nesting exists to state, and `Nest` is where it is stated.
    '''
    from cottax.core.plan import Plan
    from cottax.core.plan import Cut
    from cottax.relational.rewrites import FixedPointCut
    g = graph_of(OrderedMap({
        N('opt'): RelationalCondition((Relation(V('g'), None, Le),),
                                      (Objective(V('f'), Min),), (V('z'),), ()),
        N('D1') : call(['z', 'y2'], ['y1']),
        N('D2') : call(['z', 'y1'], ['y2']),
        N('obj'): call(['z', 'y1', 'y2'], ['f']),
        N('con'): call(['y1'], ['g']),
    }))
    return (Plan(g) + FixedPointCut((Cut(V('y2'), (N('D1'),)),),
                                    PROBLEM(N('y2')))).graph


def test_either_problem_may_be_the_outer_one(mdf):
    '''Both orderings are structurally legal, which is why nesting is *stated* -- on the
    graph, by `Nest`, and read from there.'''
    mda, = [n for n in tuple(mdf.definitions_of(AbstractConditionalNode)) if n != N('opt')]

    outer_opt = (Plan(mdf) + Nest(mda, N('opt'))).graph
    Executable.prove(outer_opt)
    outer_mda = (Plan(mdf) + Nest(N('opt'), mda)).graph
    Executable.prove(outer_mda)

    assert blocks(entries(outer_opt)[0].interior) == [['.D1', '.D2', '^solve.y2'], ['.obj'], ['.con']]
    assert blocks(entries(outer_mda)[0].interior) == [['.opt', '.D1', '.D2', '.obj', '.con']]


def test_a_problem_in_no_cycle_of_its_block_cannot_be_answered_there():
    '''The nested mirror of `driven`'s refusal: nothing comes back to it, so nothing
    determines what it owns and no interior could. Asked where answerability is asked.'''
    g = graph_of(OrderedMap({
        N('src'): call([],    ['r']),
        N('h')  : problem(['r'], ['u']),          # nothing comes back to it
        N('k')  : call(['u'], ['w']),
    }))
    with pytest.raises(ValueError, match='in no cycle'):
        Executable.prove(g)


# ---------------------------------------------------------------- nesting: `nest`

def test_enclosing_walks_up_the_forest(mdf):
    '''`enclosing(q)` is every problem `q` is nested in, empty before anything is nested.'''
    assert Nesting.of(mdf).enclosing(N('opt')) == () and Nesting.of(mdf).enclosing(MDA) == ()
    nested = (Plan(mdf) + Nest(MDA, N('opt'))).graph
    assert Nesting.of(nested).enclosing(MDA) == (N('opt'),) and Nesting.of(nested).enclosing(N('opt')) == ()
    with pytest.raises(ValueError, match='owns nothing inside'):
        Nesting.of(nested).enclosing(N('D1'))


def test_a_level_exists_only_where_a_statement_encloses_another(mdf):
    '''
    Two problems are two levels, and no more: `inner` is stated where a problem is
    nested inside another, and nowhere else. A level whose interior holds only function
    nodes needs no entry, because `Drive.body` already *is* the block minus its problem.
    '''
    deep = (Plan(mdf) + Nest(MDA, N('opt'))).graph
    Executable.prove(deep)
    # The interior's own blocking states nothing further: `subgraph` dropped the pair
    # when `opt` left, so `.mda`'s block has no nested problem under it.
    assert all(isinstance(e, Run) for e in entries(entries(entries(deep)[0].interior)[0].interior))   # the MDA's interior runs


def test_a_level_answers_one_problem(mdf):
    # A problem has one enclosing iteration, so `within` cannot key it twice.
    nested = (Plan(mdf) + Nest(MDA, N('opt'))).graph
    mda, = [n for n in tuple(nested.definitions_of(AbstractConditionalNode)) if n != N('opt')]
    with pytest.raises(ValueError, match='already answered inside'):
        Plan(nested) + Nest(mda, N('opt'))


def test_nest_refuses_a_name_that_is_not_here(mdf):
    with pytest.raises(KeyError, match='not a node'):
        Executable.prove((Plan(mdf) + Nest(MDA, N('nope'))).graph)


def test_problems_names_what_each_level_answers(mdf):
    nested = (Plan(mdf) + Nest(MDA, N('opt'))).graph
    Executable.prove(nested)
    assert [e.problem.spelling for e in entries(nested)] == ['.opt']
    assert problem_type_of(nested[N('opt')]) == 'optimise'

    interior = entries(nested)[0].interior
    assert [e.problem.spelling if isinstance(e, Solve) else None for e in entries(interior)] \
        == ['^solve.y2', None, None]
    assert problem_type_of(interior[MDA]) == 'fixed-point'


def test_answerability_is_asked_at_every_depth():
    '''An interior that no schedule could be built for is the whole blocking's refusal,
    however deep it sits: every interior is a blocking, checked as it is made.'''
    g = graph_of(OrderedMap({
        N('opt'): RelationalCondition((), (Objective(V('f'), Min),), (V('z'),), ()),
        N('h')  : problem(['r'], ['u']),
        N('a')  : call(['z', 'u', 'b'], ['a']),
        N('b')  : call(['a'],           ['b', 'r']),   # a cycle with no problem in it
        N('obj'): call(['a'],           ['f']),
    }))
    nested = (Plan(g) + Nest(N('h'), N('opt'))).graph
    with pytest.raises(ValueError, match=r'inside .*\.h.*still cyclic with no encloser'):
        Executable.prove(nested)                                     # the interior is not
    # And as data: `violations` reports it rather than raising -- the rules walk the
    # entries and never build a `Executable`.
    from cottax.core import violations
    found = list(Executable.check(nested))
    assert [type(v).__name__ for v in found] == ['StillCyclic']


# ---------------------------------------------------------------- a solve is its cycle

def test_a_condition_produced_off_the_cycle_is_a_constant():
    '''With the invariant above, "inside the block" is "on the cycle" -- so a condition
    a run block produces cannot depend on the unknowns, and is refused as a constant.'''
    g = graph_of(OrderedMap({
        N('a'): call(['u'], ['ra']),
        N('p'): problem(['ra', 'x'], ['u']),
        N('c'): call([], ['x']),
    }))
    with pytest.raises(ValueError, match="a constant is not a condition"):
        Executable.prove(AssignDriver(N('p'), DriverChoice(SelfStarting)).apply(g))


def test_a_parameter_is_a_read_held_fixed_off_the_cycle():
    '''A term the problem declares a parameter is no condition: produced off the cycle it
    is held fixed, and produced on it the proof refuses it, as it refuses driver data.'''
    def with_limit(limit_from):
        return graph_of(OrderedMap({
            N('a'): call(['u'], ['ra']),
            N('p'): RelationalCondition((Relation(V('ra'), V('x'), Eq),), (), (V('u'),),
                                        (V('x'),)),
            N('c'): call(limit_from, ['x']),
        }))
    Executable.prove(AssignDriver(N('p'), DriverChoice(SelfStarting)).apply(with_limit([])))
    with pytest.raises(ValueError, match='produced inside the block it encloses'):
        Executable.prove(AssignDriver(N('p'), DriverChoice(SelfStarting)).apply(with_limit(['u'])))


# ---------------------------------------------------------------- an inside read outside

class Sampled(Condition):
    '''A map over samples, as the maths sees it: `x` given inside per sample, `y` read back,
    the table `X` read and `Y` owned outside. Its inside holds no one value once done.'''
    owns_inside   : tuple
    reads_inside  : tuple
    reads_outside : tuple = (V('X'),)
    owns_outside  : tuple = (V('Y'),)
    inside_readable_outside = False

    def relabel(self, renaming):
        raise NotImplementedError


def sampled(**more):
    '''`Sampled` over `f: x -> t` and `g: t -> y`, with `more` nodes beside.'''
    return graph_of({N('map'): Sampled((V('x'),), (V('y'),)),
                     N('f'): call(['x'], ['t']), N('g'): call(['t'], ['y']),
                     **{N(k): d for k, d in more.items()}})


def test_an_inside_not_readable_outside_is_executable_read_by_its_results():
    Executable.prove(sampled(after=call(['Y'], ['m'])))


@pytest.mark.parametrize('place', ['x', 't', 'y'])
def test_an_inside_not_readable_outside_is_refused_a_reader_off_the_cycle(place):
    '''What it owns inside, and what its interior owns, whether or not it is read back.'''
    found, = Executable.check(sampled(after=call([place], ['m'])))
    assert (type(found).__name__, found.encloser, found.places, found.readers) == (
        'InsideReadOutside', N('map'), (V(place),), (N('after'),))


def test_an_encloser_around_it_is_off_its_cycle():
    '''A solve the map is nested in reads the results, never one sample's value.'''
    def around(reads):
        g = sampled(opt=problem(['r'], ['d']), res=call(reads, ['r']))
        f = call(['x', 'd'], ['t'])
        g = Graph({**g.definitions, N('f'): f})
        return (Plan(g) + Nest(N('map'), N('opt'))).graph
    Executable.prove(around(['Y']))
    assert [type(v).__name__ for v in Executable.check(around(['Y', 't']))] == ['InsideReadOutside']


def test_a_solve_leaves_its_inside_readable():
    g = graph_of({N('p'): problem(['r'], ['u']), N('a'): call(['u'], ['r']),
                  N('after'): call(['u', 'r'], ['m'])})
    assert g[N('p')].inside_readable_outside
    Executable.prove(g)


# ---------------------------------------------------------------- the proof a run takes

def test_a_callable_graph_is_an_executable_one_with_more_proved(two_problems, coupled_problems):
    '''A proof strengthens by implying: the executable checks run first, and a graph proved
    callable is proved executable. The graph is one value at every level.'''
    g = driven(two_problems, solving(N('ha')), solving(N('hb')))
    Runnable.prove(g)
    assert recalled(g, Executable)
    assert hash(g) == hash(driven(two_problems, solving(N('ha')), solving(N('hb'))))
    with pytest.raises(ValueError, match='no driver'):              # undriven
        Runnable.prove(two_problems)
    with pytest.raises(ValueError, match='several outermost enclosers'):       # executable's, first
        Runnable.prove(coupled_problems)


def test_a_declared_function_is_executable_but_not_callable(two_problems):
    '''A bare `FunctionalNode` is drawn, rewritten and proved executable; only running it is
    refused, and the refusal names `Implement`.'''
    g = graph_of(OrderedMap({**dict(two_problems.definitions.items()),
                          N('post'): FunctionalNode((V('f'),), (V('g'),))}))
    Executable.prove(g)
    with pytest.raises(ValueError, match=r'\.post.*`Implement` it'):
        Runnable.prove(driven(g, solving(N('ha')), solving(N('hb'))))


def test_implement_fills_the_slot_the_proof_refuses(two_problems):
    '''`Implement` wraps the declaration, so the same graph proves callable.'''
    g = graph_of(OrderedMap({**dict(two_problems.definitions.items()),
                          N('post'): FunctionalNode((V('f'),), (V('g'),))}))
    g = driven(g, solving(N('ha')), solving(N('hb')),
               Implement({N('post'): lambda f: 2 * f}))
    assert ran(g)[V('g')] == pytest.approx(6.0)


# ---------------------------------------------------------------- a fact is computed once

def test_proving_a_graph_condenses_each_block_a_bounded_number_of_times():
    '''A block's graph is held by the blocking and read by every rule, so its components
    condense once however many rules ask. Linear in the blocks -- 77 before that.'''
    import networkx as nx
    from cottax.core.plan import Cut
    from cottax.relational.rewrites import FixedPointCut
    from cottax.relational import is_optimise

    class Opt(DriverFamily):
        accepts = staticmethod(is_optimise)

    class Iterate(DriverFamily):
        accepts = staticmethod(is_fixed_point)

    g = graph_of(OrderedMap({
        N('opt'): RelationalCondition((), (Objective(V('f'), Min),), (V('z'),), ()),
        N('D1') : call(['z', 'y2'], ['y1']),
        N('D2') : call(['z', 'y1'], ['y2']),
        N('obj'): call(['z', 'y1', 'y2'], ['f']),
    }))
    g = (Plan(g) + FixedPointCut((Cut(V('y2'), (N('D1'),)),),
                                 PROBLEM(N('y2'))) + Nest(MDA, N('opt'))
         + solving(N('opt'), Opt) + solving(purposes.Solve()(N('y2')), Iterate)).graph

    count = 0
    real  = nx.condensation
    def counting(*a, **k):
        nonlocal count; count += 1
        return real(*a, **k)
    nx.condensation = counting
    try:
        stepped = Schedule.of(g).steps
    finally:
        nx.condensation = real

    # Every entry at every depth, the flat solve's interior included.
    def every(graph, depth=0):
        for entry in entries(graph):
            yield depth, entry
            if isinstance(entry, Solve):
                yield from every(entry.interior, depth + 1)
    found  = list(every(g))
    depths = {d for d, _ in found}
    assert len(stepped) == 1 and (len(depths), len(found)) == (3, 5)
    # A constant per entry and per level is the claim.
    assert count <= 4 * len(found) + 4 * len(depths), (count, found, depths)
