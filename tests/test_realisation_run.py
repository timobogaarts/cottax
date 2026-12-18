'''
A graph driven through `conditional/`, realised through `realisation/` and run by
`execution`, with the default places the surface's `assign` fills in.

The model is one implicit discipline, exact to
`u = (k + sqrt(k^2 + 4k)) / 2` with `k = 1 + x` -- and the Newton is a driver family taking a
start per unknown and a step budget per condition and reporting the steps it took,
implemented here in plain Python. Its data arrives keyed by role, and its places are the
ones `AssignDriver` recorded, so a rename moves a start and the Newton never notices.
'''

import math

import pytest
from typing import Any

from jax.tree_util import DictKey

from cottax.core import FunctionalNode
from cottax.core.plan import Plan, Rename
from cottax.consumers.execution import Runnable, run as run_graph
from cottax.consumers.execution.interface import DriverImplementation
import dataclasses

from cottax.assemblies.jax import absolute
from graphs import graph_from_pytree
import purposes
from cottax.core.frozen import OrderedMap
from cottax.pytree.path import NodePath, VarPath
from cottax.core.conditional import DriverFamily, PerCondition, PerUnknown, Side
from cottax.core.realisation import implemented
from cottax.relational import Eq, Relation, RelationalCondition, is_root_find
from cottax.consumers.execution import GraphWithValues


def v(name: str) -> VarPath:
    return VarPath((DictKey(name),))


X, K, U, Y, R_U, F = (v(s) for s in ('x', 'k', 'u', 'y', 'r_u', 'f'))
CLOSE = NodePath((DictKey('DiscA.close'),))


def call(reads, owns, fn) -> 'FunctionalNode':
    return implemented(FunctionalNode(tuple(reads), tuple(owns)), fn)


def model():
    '''Mesh -> [DiscA, DiscA.close, DiscB] -> Objective, the middle block coupled.'''
    return graph_from_pytree({
        'Mesh'       : call([X],       [K],   lambda x: 1.0 + x),
        'DiscA'      : call([U, K, Y], [R_U], lambda u, k, y: u * u - k * y),
        'DiscA.close': RelationalCondition((Relation(R_U, None, Eq),), (), (U,), ()),
        'DiscB'      : call([U],       [Y],   lambda u: 1.0 + u),
        'Objective'  : call([U, Y],    [F],   lambda u, y: u + y),
    })


def exact_u(x: float) -> float:
    k = 1.0 + x
    return (k + math.sqrt(k * k + 4.0 * k)) / 2.0


# ---------------------------------------------------------------- the roles and the driver

class Start(PerUnknown):
    '''Where each unknown starts.'''
    side = Side.IN

class Budget(PerCondition):
    '''How many steps the solve may take.'''
    side = Side.IN

class Steps(PerCondition):
    '''How many it took.'''
    side = Side.OUT


class Newton(DriverFamily):
    '''A root find from a start, within a step budget, reporting the steps it took: the
    family, and nothing that runs.'''

    accepts = staticmethod(is_root_find)
    requires = (Start, Budget)
    optional = (Steps,)


class ScalarNewton(DriverImplementation):
    '''`Newton` in plain Python: scalar, finite differences, on the one condition held
    against zero.'''

    family   = Newton
    supports = (Steps,)

    def __call__(self, posed, context, data) -> tuple[Any, ...]:
        (x,), (budget,) = data[Start], data[Budget]
        gap = lambda x: posed.conditions((x,), context)[0]
        for step in range(budget):
            r = gap(x)
            if abs(r) < 1e-13:
                break
            h = 1e-7 * (abs(x) + 1.0)
            x -= r * h / (gap(x + h) - r)
        return (x,), {Steps: (step,)}


newton = ScalarNewton()


assign, implement = absolute.assign, absolute.implement

START  = Start()(U)                     # each role names its own places: this test's `Start`,
BUDGET = Budget()(v('DiscA.close'))     # not core's, though both spell `^start`
STEPS  = Steps()(v('DiscA.close'))


def run(graph, given) -> OrderedMap:
    return run_graph(GraphWithValues(graph, OrderedMap(given)))


def driven(implementation=newton, *after) -> Plan:
    '''The model, `Newton` assigned at its defaults, its steps asked for, and implemented by
    `implementation`.'''
    plan = Plan(model()) + assign(CLOSE, Newton, optional=(Steps,))
    for op in (*after, implement({CLOSE: implementation})):
        plan = plan + op
    return plan


# ---------------------------------------------------------------- the run

def test_role_places_are_minted_off_each_unknown_and_off_the_problem():
    '''Each role names its places: off the unknown it stands for, or off the problem.'''
    driver = driven().graph[CLOSE].driver
    assert (driver.places[Start], driver.places[Budget], driver.places[Steps]
            ) == ((START,), (BUDGET,), (STEPS,))


def test_a_role_subclass_is_a_purpose_of_its_own():
    '''A subclass of a role is another role (`test_contracts.py`), so it names its places by
    itself: two roles on one node never share a place.'''
    class Warm(Start):
        '''A start of its own kind.'''
    assert Warm()(U) != START and str(Warm()) == '^warm'


def test_a_start_renamed_onto_a_model_is_still_the_start():
    '''A warm start from another node's output: one place moved, the role untouched --
    the Newton reads `Start` and never learns where it came from.'''
    graph = driven(newton, Rename(CLOSE, ((START, K),))).graph
    assert graph[CLOSE].driver.data[Start] == (K,)
    out = run(graph, {X: 1.0, BUDGET: 50})
    assert math.isclose(out[U], exact_u(1.0), rel_tol=1e-12)


def test_a_realised_graph_is_drawn_by_its_statement():
    '''`driven.Driven` forwards no relation, so a drawing asks the problem.'''
    from cottax.consumers.visualization.kinds import problem_type_of
    graph = driven().graph
    assert problem_type_of(graph[CLOSE]) == problem_type_of(model()[CLOSE]) != 'stated'
