'''
What can run (`Runnable`), and running it (`run`) on the values it carries: its steps in order,
each called on the values so far (`walk`). It knows no library, and is the same under any of them.
'''

from collections.abc import Iterable, Iterator, Mapping
from typing import Any

from ...core import (
    ConditionalNode, FunctionalNode,  Label, Graph, NodeDefinition,
    Place, per_node_check, Rules, Run, Schedule, Step, Violation)
from ...core.conditional import DriverChoice
from ...core.frozen import OrderedMap, checked
from ...core.realisation import Realised, implementation_of, is_implemented
from ...core.valued import Valued, values_of, without_values
from .interface import DriverImplementation
from .interface_types import Posed
from .refusals import (
    AnsweredUnlike, ImplementsAnother, NotADriverImplementation, NotCallable, NotSupported,
    ReturnedUnlike,
)


# ============================================================================ what can run
# Realised Graph that can be called (all implementations are callable for functional nodes
# and a backend serving its driver for conditional nodes)

@per_node_check
def check_function_callable[N: Label, V: Place](name: N, node: NodeDefinition[V]
                                                ) -> Iterator[Violation]:
    '''
    Callable function for functional nodes
    '''
    if isinstance(node, FunctionalNode) and is_implemented(node) \
            and not callable(implementation_of(node)):
        yield NotCallable(name, implementation_of(node))


@per_node_check
def check_implements_its_driver[N: Label, V: Place](name: N, node: NodeDefinition[V]
                                                    ) -> Iterator[Violation]:
    '''The implementation is a backend, of the driver's family, supporting the optional roles it uses.'''
    if isinstance(node, ConditionalNode) and node.driver is not None and is_implemented(node):
        implementation, driver = implementation_of(node), node.driver
        if not isinstance(implementation, DriverImplementation):
            yield NotADriverImplementation(name, implementation)
        else:
            yield from serves(name, implementation, driver.choice)


def serves[N: Label](name: N, implementation: DriverImplementation, choice: DriverChoice
                     ) -> Iterator[Violation]:
    '''Whether `implementation` can run a driver of `choice`: it serves that family, and supports
    each option chosen. What the family takes it is always given. Asked of a driven node, and
    by `Drive` of the driver it is about to place.'''
    if implementation.family is not choice.family:
        yield ImplementsAnother(name, choice.family.__name__, implementation.family.__name__)
    elif unsupported := tuple(r.__name__ for r in choice.optional if r not in implementation.supports):
        yield NotSupported(name, type(implementation).__name__, unsupported)


class RunnableNodes(Rules):
    '''Every function's implementation callable, every driver's backend serving its family.'''
    rules = (check_function_callable, check_implements_its_driver)


class Runnable(Realised, RunnableNodes):
    '''A realised graph whose every implementation is callable / driver implemented.'''



# ============================================================================ running it

@checked(Runnable.check, Valued.check)
def run[N: Label, V: Place](graph: Graph[N, V]) -> OrderedMap[V, Any]:
    '''Every place with a value: the inputs, as the graph carries them (`with_values`), and
    everything it computes but what is inside an encloser and not readable outside it
    (`inside_readable_outside`), which has no one value.'''
    env = Env(values_of(graph))
    walk(without_values(graph), env)        # an interior is a static key: no array on its places
    return OrderedMap.trusted(tuple(env.values), env.values.values())


class Env[V]:
    '''The values so far during a walk, by place.'''

    __slots__ = ('values',)

    def __init__(self, values: Iterable[tuple[V, Any]] | Mapping[V, Any] = ()) -> None:
        self.values : dict[V, Any] = dict(values)

    def read(self, places: Iterable[V]) -> tuple[Any, ...]:
        return tuple(self.values[p] for p in places)

    def write(self, places: tuple[V, ...], values: Iterable[Any]) -> None:
        self.values.update(zip(places, values, strict=True))


def walk[V: Place](graph: Graph[Any, V], env: Env[V], wanted: tuple[V, ...] | None = None) -> None:
    '''`graph`'s steps in order, each called on the values so far and writing what its node owns:
    every step, or only those `wanted` needs. What a step raises names its node (`blamed`).'''
    steps = Schedule.of(graph).steps
    for step in steps if wanted is None else _needed(graph, steps, wanted):
        name = step.node if isinstance(step, Run) else step.encloser
        try:
            if isinstance(step, Run):
                _call(name, graph[name], env)
            else:
                _call_enclosing(name, graph[name], step.interior.graph, env)
        except Exception as e:
            _blame(e, name)
            raise


def _needed[V: Place](graph: Graph[Any, V], steps: tuple[Step, ...], wanted: Iterable[V]) -> list[Step]:
    '''Those of `steps` that `wanted` needs, in order: from the last back, each writing a place
    still needed, whose own reads are needed then.'''
    needed, found = set(wanted), []
    for step in reversed(steps):
        node = graph[step.node if isinstance(step, Run) else step.encloser]
        reads, owns = node.reads, node.owns
        if not isinstance(step, Run):
            inside = step.interior.graph
            reads, owns = (*reads, *inside.boundary_inputs), (*owns, *inside.owned_variables)
        if not needed.isdisjoint(owns):
            found.append(step)
            needed.update(reads)
    return found[::-1]


def blamed(e: BaseException) -> Any:
    '''The node whose step raised `e`, the innermost; `None` if no step did.'''
    return getattr(e, '_cottax_node', None)


def _blame(e: Exception, name: Any) -> None:
    if blamed(e) is None:
        try:
            e._cottax_node = name
        except AttributeError:                    # an exception refusing attributes: the note alone
            pass
        e.add_note(f'raised at node {name!r}')


def _call(name: Any, node: Any, env: Env) -> None:
    '''A body returns the value at its one owned place, or one value per place.'''
    result = implementation_of(node)(*env.read(node.reads))
    if len(node.owns) > 1 and (got := _miscount(result, len(node.owns))):
        raise ReturnedUnlike(name, len(node.owns), node.owns, got).raised
    env.write(node.owns, (result,) if len(node.owns) == 1 else result)


def _miscount(result: Any, count: int) -> str | None:
    '''What came back where `count` values should have; `None` where they did.'''
    try:
        return None if len(result) == count else f'{len(result)} values'
    except TypeError:
        return f'one {type(result).__name__}'


def _call_enclosing(name: Label, node: ConditionalNode, interior: Graph, env: Env) -> None:
    '''`_call` for a node that takes a function, its interior, besides values: its backend
    evaluates the interior as it likes, and what the node owns is written.'''
    driver = node.driver
    posed  = Posed(node.condition, tuple(driver.reports), interior)

    # Call: posed what the values mean and what is asked back, nothing of the graph
    values, reports = implementation_of(node)(
        posed,
        env.read(posed.context_places),
        {role: env.read(places) for role, places in driver.data.items()})

    # Write what is answered, and the reports
    if got := _miscount(values, len(posed.answered)):
        raise AnsweredUnlike(name, type(implementation_of(node)).__name__, len(posed.answered),
                             posed.answered, got).raised
    env.write(posed.answered, values)
    for role, places in driver.reports.items():
        env.write(places, reports[role])
    # Give the interior's own places their values, at what was answered inside: where there is
    # one value inside to give them at.
    if node.inside_readable_outside:
        walk(interior, env)
