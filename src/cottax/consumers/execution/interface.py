'''
Execution asks of a place:

1. What a data structure holding it is, and how it is read and written (Answer)

Of a feature:

2. Driver implementations, each serving a DriverFamily (Choice)
'''

from abc import abstractmethod
from collections.abc import Iterable, Iterator, Mapping
from typing import Any, ClassVar

from ...core import Label, Place, Violation
from ...core.frozen import AbstractClassVar, Answer, Choice, Frozen, OrderedMap
from ...core.conditional import DriverChoice, DriverFamily, Role
from .interface_types import Answered, ByRole, Context, Posed, check_supports
from .refusals import ImplementsAnother, NotSupported


# ============================================================================ registered

class DataStructure[V: Place](Answer):
    '''
    A caller's data, indexed by places: registered for the place classes it indexes, and
    handed the data on each call. A slot holding `None` holds no value.
    '''

    about = Place

    @abstractmethod
    def holds(self, data: Any, place: V) -> bool:
        '''Whether `data` has a slot at `place`.'''

    @abstractmethod
    def places(self, data: Any) -> tuple[V, ...]:
        '''Every place `data` holds a value at, the innermost: a slot holding `None` is none.'''

    @abstractmethod
    def read(self, data: Any, places: Iterable[V]) -> OrderedMap[V, Any]:
        '''The value in `data` at each of `places`, in that order, `None` where its slot
        holds none; refuses a place it does not hold.'''

    @abstractmethod
    def write(self, data: Any, values: Mapping[V, Any]) -> Any:
        '''`data` with `values` written; refuses a place it cannot hold.'''


# ============================================================================ chosen

class DriverImplementation(Frozen, Choice):
    '''
    A backend: what runs a driver of one family (`family`). It is always given what the
    family requires, and may leave it unread (a solver starting itself). `supports` is what of
    the family's `optional` it can serve -- optional data it reads, reports it makes; a driver
    asking for anything else is refused before it runs, not silently dropped. Its options
    (tolerances, step limits) are its own fields, not the graph's.

    Handed in as: per problem, `Plan(graph) + Implement({name: Newton()})`, or for every
    problem by `Drive`, which picks the first of its backends serving each.
    '''

    family   : AbstractClassVar[type[DriverFamily]]
    supports : ClassVar[tuple[type[Role], ...]] = ()

    class_checks = (check_supports,)

    @abstractmethod
    def __call__[V: Place](self, posed: Posed[V], context: Context,
                           data: ByRole) -> tuple[Answered, ByRole]:
        '''
        Use the driver to solve.

        Parameters
        ----------

        posed : Posed
            What the values mean, the reports asked back, and the interior they are tried
            through (`posed.conditions`). Static.
        context : Context
            A value per place of `posed.context_places`: what the interior reads from outside.
        data  : ByRole
            Values that the driver needs (tolerance, initial guess) keyed by role: one entry
            per role the driver takes, so `role in data` says whether it takes that role.

        Returns
        -----------
        [tuple[Any], Mapping[type[Role], Any]] = [Answered, ByRole]
        One value per place of `posed.answered` (the unknowns, for a solve) and,
        per role in `posed.reports`, its values (e.g. trajectory.)
        '''

    def check_serves(self, name: Label, choice: DriverChoice) -> Iterator[Violation]:
        '''Whether this can run a driver of `choice` on the node `name`: of its family, every
        option chosen supported. What the family requires it is always given.'''
        if self.family is not choice.family:
            yield ImplementsAnother(name, choice.family.__name__, self.family.__name__)
        elif unsupported := tuple(r.__name__ for r in choice.optional if r not in self.supports):
            yield NotSupported(name, type(self).__name__, unsupported)


__all__ = ['DataStructure', 'DriverImplementation']
