'''
What a run takes, a `Model`; what a driver's implementation is handed and returns: the problem
`Posed`, the `ConditionMap` it tries values through, and the values it is written against.
'''

from abc import abstractmethod
from collections.abc import Iterator, Mapping
from typing import Any, Protocol

from ...core import ConditionalNode, Graph, Place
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
'''What a condition map needs besides the unknowns: opaque, and passed on unchanged --
`args` in optimistix and scipy.'''

type ByRole = Mapping[type[Role], tuple[Any, ...]]
'''Per role of the driver, one value per place of the role's slot: the data it takes, or
the reports it makes.'''


class ConditionMap(Frozen):
    '''
    A condition node's values as a function: unknowns tuple first, then context tuple.

    See `InteriorConditionMap` for the common case.
    '''

    @abstractmethod
    def __call__(self, unknowns: Unknowns, context: Context) -> ConditionValues:
        '''The value at each of the node's reads: its conditions, then its parameters.'''


class Posed[V: Place](Frozen):
    '''
    The problem a driver implementation solves, all static: the condition node, the reports
    asked back, the condition map it tries values through, and where the context is read.
    '''

    condition  : ConditionalNode[V]
    '''The condition node answered, without its driver: its unknowns, its conditions, and
    what they mean.'''

    reports    : tuple[type[Role], ...]
    '''The roles asked back: those the driver reports at.'''
    
    conditions : ConditionMap
    '''`conditions(unknowns, context)`: the value at each of `condition.reads`, the
    conditions then the parameters, which the solve holds fixed.'''

    context_places : tuple[V, ...]
    '''Where each value of the context is read: a parameter among them.'''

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


__all__ = ['Model', 'Unknowns', 'Answered', 'ConditionValues', 'Context', 'ByRole', 'ConditionMap', 'Posed']
