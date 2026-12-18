'''
What a run takes, a `Model`; what a driver's implementation is handed and returns: the problem
`Posed`, and the values it is written against.
'''

from collections.abc import Iterator, Mapping
from functools import cached_property
from typing import Any, Protocol

from ...core import Condition, Graph, Place
from ...core.frozen import Frozen, Violation
from ...core.conditional import Role
from .refusals import SupportsWhatIsNotOptional, SupportsWithoutNeeds


class Model(Protocol):
    '''A declared model as a run takes it: its plan's graph and the values given with it.'''

    graph : Graph
    given : Mapping[Place, Any]


type Unknowns = tuple[Any, ...]
'''One value per unknown of the node answered, in `node.unknowns` order.'''

type Answered = tuple[Any, ...]
'''One value per place a backend answers, in `Posed.answered` order: the unknowns, for a solve.'''

type ConditionValues = tuple[Any, ...]
'''One value per condition of the node answered, in `node.conditions` order.'''

type Context = tuple[Any, ...]
'''What `Posed.conditions` needs besides the unknowns: opaque, and passed on unchanged --
`args` in optimistix and scipy.'''

type ByRole = Mapping[type[Role], tuple[Any, ...]]
'''Per role of the driver, one value per place of the role's slot: the data it takes, or
the reports it makes.'''


class Posed[V: Place](Frozen):
    '''
    The problem a driver implementation solves, all static: the condition, the reports asked
    back, and the interior its values are tried through. It hashes and compares by value.
    '''

    condition : Condition[V]
    '''The condition answered: its unknowns, its conditions, and what they mean.'''

    reports   : tuple[type[Role], ...]
    '''The roles asked back: those the driver reports at.'''

    interior  : Graph[Any, V]
    '''The graph inside, walked once per call of `conditions`.'''

    @cached_property
    def context_places(self) -> tuple[V, ...]:
        '''Where each value of the context is read, fixed while the solve iterates: what the
        interior reads from outside but the unknowns, and what the condition reads that the
        interior does not produce (a parameter).'''
        inside = {*self.condition.owns_inside, *self.interior.owned_variables}
        return tuple(dict.fromkeys(p for p in (*self.interior.boundary_inputs, *self.condition.reads)
                                   if p not in inside))

    def conditions(self, unknowns: Unknowns, context: Context,
                   wanted: tuple[V, ...] | None = None) -> ConditionValues:
        '''
        The interior run once, the unknowns at `unknowns`.

        Args:
            unknowns: A value per place of `condition.owns_inside`.
            context: A value per place of `context_places`.
            wanted: Which of `condition.reads` to give, only the nodes they need being run;
                all of them, the whole interior run, where left out.

        Returns:
            One value per place of `wanted`, in that order, or of `condition.reads`: the
            conditions, then the parameters.
        '''
        from .walk import Env, walk      # mutual recursion: a solve walks its interior, a walk meets solves
        env = Env(zip(self.context_places, context, strict=True))
        env.write(self.condition.owns_inside, unknowns)
        walk(self.interior, env, wanted)
        return env.read(self.condition.reads if wanted is None else wanted)

    @property
    def answered(self) -> tuple[V, ...]:
        '''The places an implementation returns a value at, in order: what the condition owns
        inside, where that holds one value once it is done, then what it owns outside.'''
        inside = self.condition.owns_inside if self.condition.inside_readable_outside else ()
        return inside + self.condition.owns_outside

    def fixed(self, places: tuple[V, ...], context: Context) -> tuple[Any, ...]:
        '''The value of each of `places` in `context`, read with no unknown: a parameter an
        implementation needs before it tries any (an initial value, a span).'''
        at = dict(zip(self.context_places, context, strict=True))
        return tuple(at[p] for p in places)


def check_supports(cls: type) -> Iterator[Violation]:
    '''A backend's: what it supports is what its family lists as optional, and with a report
    what that report needs (a `Trajectory` is made at the `Times` given).'''
    if extra := tuple(r.__name__ for r in cls.supports if r not in cls.family.optional):
        yield SupportsWhatIsNotOptional(cls.__name__, extra, cls.family.__name__)
    if unread := tuple(dict.fromkeys(n.__name__ for r in cls.supports for n in r.needs
                                     if n not in cls.supports)):
        yield SupportsWithoutNeeds(cls.__name__, unread)


__all__ = ['Model', 'Unknowns', 'Answered', 'ConditionValues', 'Context', 'ByRole', 'Posed']
