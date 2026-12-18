'''
DoE condition: sweeps and collects variables
'''

from collections.abc import Iterator

from ..core import Condition, Place, Renaming, Violation
from ..core.frozen import Frozen


class Swept[V: Place](Frozen):
    '''`place` given one row of `table` per sample.'''

    place : V
    table : V

    def relabel(self, renaming: Renaming[V]) -> 'Swept[V]':
        return Swept(*(renaming.get(p, p) for p in (self.place, self.table)))

    def __repr__(self) -> str:
        return f'{self.place} in {self.table}'


class Collected[V: Place](Frozen):
    '''`place`'s value per sample, stacked into `table`.'''

    place : V
    table : V

    def relabel(self, renaming: Renaming[V]) -> 'Collected[V]':
        return Collected(*(renaming.get(p, p) for p in (self.place, self.table)))

    def __repr__(self) -> str:
        return f'{self.table} of {self.place}'


def check_sweeps_and_collects(c: 'DoeCondition') -> Iterator[Violation]:
    '''Something is swept and something collected.'''
    if not c.sweeps or not c.collects:
        yield NothingToSample('sweeps' if not c.sweeps else 'collects')


class DoeCondition[V: Place](Condition[V]):
    '''
    What is inside, run once per sample. 
    '''

    sweeps   : tuple[Swept[V], ...]
    collects : tuple[Collected[V], ...]

    inside_readable_outside = False

    checks = (check_sweeps_and_collects,)

    @property
    def owns_inside(self) -> tuple[V, ...]:
        '''The places swept.'''
        return tuple(s.place for s in self.sweeps)

    @property
    def reads_inside(self) -> tuple[V, ...]:
        '''The places collected.'''
        return tuple(c.place for c in self.collects)

    @property
    def reads_outside(self) -> tuple[V, ...]:
        '''The tables of samples.'''
        return tuple(s.table for s in self.sweeps)

    @property
    def owns_outside(self) -> tuple[V, ...]:
        '''The tables of results.'''
        return tuple(c.table for c in self.collects)

    def relabel(self, renaming: Renaming[V]) -> 'DoeCondition[V]':
        return DoeCondition(tuple(s.relabel(renaming) for s in self.sweeps),
                            tuple(c.relabel(renaming) for c in self.collects))

    def __repr__(self) -> str:
        return (f'DoeCondition({", ".join(map(repr, self.collects))}; '
                f'{", ".join(map(repr, self.sweeps))})')


def is_doe(condition: object) -> bool:
    '''A DoE: what `Sampling` answers.'''
    return isinstance(condition, DoeCondition)


# ----------------------------------------------------------------- violation finals

class NothingToSample(Violation):
    lacking : str
    error    = ValueError
    template = 'a DoE that {lacking} nothing: name what it sweeps and what it collects'
