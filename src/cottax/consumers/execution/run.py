'''
What can run (`Runnable`), and running it (`run`).
'''

from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any

from ...core import (
    ConditionalNode, FunctionalNode,  Label, Graph, NodeDefinition,
    Place, per_node_check, Rules, Run, Schedule, Violation, ConditionalNode)
from ...core.frozen import OrderedMap, checked
from ...core.conditional import DriverChoice
from ...core.realisation import Realised, implementation_of, is_implemented
from .interface import DriverImplementation
from .interface_types import ConditionMap, ConditionValues, Context, Posed, Unknowns
from .refusals import (
    AnsweredUnlike, ImplementsAnother, NotADriverImplementation, NotCallable, NotSupported,
    ReturnedUnlike,
)
from .valued import GraphWithValues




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
# Running a Runnable with a value at each of its inputs.

@checked(Runnable.check)
def run[N: Label, V: Place](valued: GraphWithValues[Graph[N, V], V]
                            ) -> OrderedMap[V, Any]:
    '''Every place with a value: the inputs, and everything the graph computes but what is inside
    an encloser and not readable outside it (`inside_readable_outside`), which has no one value.'''
    env = Env(valued.values)
    walk(valued.graph, env, _call_enclosing)
    return OrderedMap.trusted(tuple(env.values), env.values.values())


# ------------------------------------------------ internal walking

class Env[V]:
    '''The values so far during a walk, by place.'''

    __slots__ = ('values',)

    def __init__(self, values: Iterable[tuple[V, Any]] | Mapping[V, Any] = ()) -> None:
        self.values : dict[V, Any] = dict(values)

    def read(self, places: Iterable[V]) -> tuple[Any, ...]:
        return tuple(self.values[p] for p in places)

    def write(self, places: tuple[V, ...], values: Iterable[Any]) -> None:
        self.values.update(zip(places, values, strict=True))

type AtEnclosed = Callable[[Label, ConditionalNode, Graph, Env], None]
'''What a walk does at an `Enclosed`, handed the encloser's name, the encloser, its interior and
the values so far: it writes what the encloser answers, and walks the interior if it wants its
values.'''


def walk(graph: Graph, env: Env, at_enclosed: AtEnclosed) -> None:
    '''`graph`'s steps in order, a `Run` called and an `Enclosed` handed to `at_enclosed`: `run` is
    this loop with `_call_enclosing` at one. What a step raises names its node (`blamed`).'''
    for step in Schedule.of(graph).steps:
        name = step.node if isinstance(step, Run) else step.encloser
        try:
            if isinstance(step, Run):
                _call(name, graph[name], env)
            else:
                at_enclosed(name, graph[name], step.interior.graph, env)
        except Exception as e:
            _blame(e, name)
            raise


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
    conditions = InteriorConditionMap.posing(node, interior)
    driver = node.driver
    posed = Posed(node.condition, driver.reports.keys(), conditions, conditions.context_places)

    # Call: posed what the values mean and what is asked back, nothing of the graph
    values, reports = implementation_of(node)(
        posed,
        env.read(conditions.context_places),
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
        walk(interior, env, _call_enclosing)


class InteriorConditionMap[N: Label, V: Place](ConditionMap):
    '''A condition map by one walk of a solve's interior. It holds a graph and places, so
    it hashes and compares by value.'''

    interior       : Graph[N, V]
    unknowns       : tuple[V, ...]
    '''Where the unknowns' values go.'''
    context_places : tuple[V, ...]
    '''What the interior reads from outside, the unknowns aside: where `context` goes,
    in order. Fixed while the solve iterates.'''
    conditions     : tuple[V, ...]
    '''Where the answer is read: the condition's reads, its conditions then its parameters.'''

    @classmethod
    def posing(cls, node: ConditionalNode[V], interior: Graph[N, V]
               ) -> 'InteriorConditionMap[N, V]':
        '''The map `run` hands `node`'s driver, `interior` its `Enclosed`'s. Fixed: what the
        interior reads from outside, and what the condition reads that the interior does not
        produce (a parameter); the map answers at every condition read.'''
        solved   = set(node.owns_inside)
        stated   = node.condition.reads
        produced = set(interior.owned_variables)
        fixed    = tuple(dict.fromkeys(
            p for p in (*interior.boundary_inputs, *stated)
            if p not in solved and p not in produced))
        return cls(interior, node.owns_inside, fixed, stated)

    def __call__(self, unknowns: Unknowns, context: Context) -> ConditionValues:
        env = Env(zip(self.context_places, context, strict=True))
        env.write(self.unknowns, unknowns)
        walk(self.interior, env, _call_enclosing)
        return env.read(self.conditions)
