'''
`RecurrenceCondition`: what is inside run step after step, what a step carries handed to the next,
a row of each table swept given to it, and what is collected stacked. One that carries nothing is
a DoE (`is_doe`): its steps are independent samples.
'''

from collections.abc import Iterator

from ..core import Condition, Place, Renaming, Violation
from ..core.frozen import Frozen


class Swept[V: Place](Frozen):
    '''`place` given one row of `table` per step.'''

    place : V
    table : V

    def relabel(self, renaming: Renaming[V]) -> 'Swept[V]':
        return Swept(*(renaming.get(p, p) for p in (self.place, self.table)))

    def __repr__(self) -> str:
        return f'{self.place} in {self.table}'


class Collected[V: Place](Frozen):
    '''`place`'s value per step, stacked into `table`.'''

    place : V
    table : V

    def relabel(self, renaming: Renaming[V]) -> 'Collected[V]':
        return Collected(*(renaming.get(p, p) for p in (self.place, self.table)))

    def __repr__(self) -> str:
        return f'{self.table} of {self.place}'


class Carried[V: Place](Frozen):
    '''`state` given at each step what the step before computed at `next`: at the first, the
    value held at `initial`. The last step's `next` is written at `final`.'''

    state   : V
    next    : V
    initial : V
    final   : V

    def relabel(self, renaming: Renaming[V]) -> 'Carried[V]':
        return Carried(*(renaming.get(p, p) for p in (self.state, self.next, self.initial, self.final)))

    def __repr__(self) -> str:
        return f'{self.state} <- {self.next} from {self.initial} to {self.final}'


def check_steps_differ(c: 'RecurrenceCondition') -> Iterator[Violation]:
    '''A step differs from the one before: something is carried or swept.'''
    if not (c.carries or c.sweeps):
        yield NothingVaries()


def check_something_comes_out(c: 'RecurrenceCondition') -> Iterator[Violation]:
    '''Something is given back: what is carried last, or what is collected.'''
    if not (c.carries or c.collects):
        yield NothingComesOut()


def check_length_is_said_once(c: 'RecurrenceCondition') -> Iterator[Violation]:
    '''The number of steps is the tables' length, or `steps` where there is no table.'''
    if c.carries and not c.sweeps and c.steps is None:
        yield LengthUnsaid()
    if c.sweeps and c.steps is not None:
        yield LengthSaidTwice(c.steps, tuple(s.table for s in c.sweeps))
    if c.steps is not None and not (isinstance(c.steps, int) and c.steps > 0):
        yield StepsNotACount(c.steps)


class RecurrenceCondition[V: Place](Condition[V]):
    '''
    What is inside, run once per step, in order: `x[k+1] = f(x[k], w[k])`, `y[k] = g(x[k], w[k])`,
    `x` carried, `w` swept, `y` collected.

    Without `carries` no step depends on another: a DoE. The initial values and the number of
    steps are part of the problem, as an ODE's initial values and span are. A state is owned, so
    it is not collected itself: its `next` is, the history from the first step's result on.
    '''

    sweeps   : tuple[Swept[V], ...]     = ()
    collects : tuple[Collected[V], ...] = ()
    carries  : tuple[Carried[V], ...]   = ()
    steps    : int | None               = None
    '''How many steps, where no table says.'''

    inside_readable_outside = False

    checks = (check_steps_differ, check_something_comes_out, check_length_is_said_once)

    @property
    def owns_inside(self) -> tuple[V, ...]:
        '''The states carried, then the places swept.'''
        return (*(c.state for c in self.carries), *(s.place for s in self.sweeps))

    @property
    def reads_inside(self) -> tuple[V, ...]:
        '''What is carried on to the next step, then the places collected.'''
        return (*(c.next for c in self.carries), *(c.place for c in self.collects))

    @property
    def reads_outside(self) -> tuple[V, ...]:
        '''The initial values, then the tables swept.'''
        return (*(c.initial for c in self.carries), *(s.table for s in self.sweeps))

    @property
    def owns_outside(self) -> tuple[V, ...]:
        '''The final values, then the tables collected into.'''
        return (*(c.final for c in self.carries), *(c.table for c in self.collects))

    def relabel(self, renaming: Renaming[V]) -> 'RecurrenceCondition[V]':
        return RecurrenceCondition(tuple(s.relabel(renaming) for s in self.sweeps),
                                   tuple(c.relabel(renaming) for c in self.collects),
                                   tuple(c.relabel(renaming) for c in self.carries), self.steps)

    def __repr__(self) -> str:
        parts = [', '.join(map(repr, held)) for held in (self.carries, self.collects, self.sweeps) if held]
        return f'RecurrenceCondition({"; ".join((*parts, *(() if self.steps is None else (f"{self.steps} steps",))))})'


def is_recurrence(condition: object) -> bool:
    '''A recurrence, a DoE among them: what `Scan` answers.'''
    return isinstance(condition, RecurrenceCondition)


def is_doe(condition: object) -> bool:
    '''A recurrence carrying nothing, its steps independent: what `Map` answers.'''
    return is_recurrence(condition) and not condition.carries


# ----------------------------------------------------------------- violation finals

class NothingVaries(Violation):
    error    = ValueError
    template = 'it sweeps and carries nothing, so every step is the same: name what it sweeps or carries'


class NothingComesOut(Violation):
    error    = ValueError
    template = 'it collects and carries nothing, so nothing comes out: name what it collects or carries'


class LengthUnsaid(Violation):
    error    = ValueError
    template = 'it sweeps no table, so nothing says how many steps it takes: give `steps`'


class LengthSaidTwice(Violation):
    steps  : object
    tables : tuple[Place, ...]
    error    = ValueError
    template = ('it takes as many steps as {tables!r} have rows, and is given `steps` {steps!r} too: '
                'leave `steps` out')


class StepsNotACount(Violation):
    steps : object
    error    = ValueError
    template = '`steps` is a positive int, known when the graph is built; got {steps!r}'
