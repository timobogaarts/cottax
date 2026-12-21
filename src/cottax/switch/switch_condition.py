'''
Switch condition: hands places to its arms, and chooses places from what one of them gives.
'''

from collections.abc import Iterator

from ..core import Condition, Place, Renaming, Violation
from ..core.frozen import Frozen


class Handed[V: Place](Frozen):
    '''`place`'s value, read by the arms at `copy`.'''

    place : V
    copy  : V

    def relabel(self, renaming: Renaming[V]) -> 'Handed[V]':
        return Handed(*(renaming.get(p, p) for p in (self.place, self.copy)))

    def __repr__(self) -> str:
        return f'{self.copy} = {self.place}'


class Chosen[V: Place](Frozen):
    '''`place` is the value at one of `arms`: the first where the selector is 0.'''

    place : V
    arms  : tuple[V, ...]

    def relabel(self, renaming: Renaming[V]) -> 'Chosen[V]':
        return Chosen(renaming.get(self.place, self.place),
                      tuple(renaming.get(p, p) for p in self.arms))

    def __repr__(self) -> str:
        return f'{self.place} from {" | ".join(map(str, self.arms))}'


def check_arms_alike(c: 'SwitchCondition') -> Iterator[Violation]:
    '''Every place chosen has as many arms, two or more.'''
    counts = {chosen.place: len(chosen.arms) for chosen in c.chooses}
    if len(set(counts.values())) != 1 or min(counts.values()) < 2:
        yield ArmsUnlike(tuple(counts.items()))


def check_outside_are_arms(c: 'SwitchCondition') -> Iterator[Violation]:
    '''Each place in `arms_outside` is an arm.'''
    arms = {p for chosen in c.chooses for p in chosen.arms}
    if stray := tuple(p for p in c.arms_outside if p not in arms):
        yield OutsideNoArm(stray)


class SwitchCondition[V: Place](Condition[V]):
    '''
    What is inside, run for the arm `selector` names. An arm in `arms_outside` is computed
    outside, whatever is selected, and only read here.
    '''

    selector     : V
    hands        : tuple[Handed[V], ...]
    chooses      : tuple[Chosen[V], ...]
    arms_outside : tuple[V, ...] = ()

    inside_readable_outside = False

    checks = (check_arms_alike, check_outside_are_arms)

    @property
    def owns_inside(self) -> tuple[V, ...]:
        '''The copies the arms read.'''
        return tuple(h.copy for h in self.hands)

    @property
    def reads_inside(self) -> tuple[V, ...]:
        '''The arms computed inside.'''
        return tuple(dict.fromkeys(p for c in self.chooses for p in c.arms if p not in self.arms_outside))

    @property
    def reads_outside(self) -> tuple[V, ...]:
        '''The selector, what is handed, and the arms outside.'''
        return tuple(dict.fromkeys((self.selector, *(h.place for h in self.hands), *self.arms_outside)))

    @property
    def owns_outside(self) -> tuple[V, ...]:
        '''The places chosen.'''
        return tuple(c.place for c in self.chooses)

    def relabel(self, renaming: Renaming[V]) -> 'SwitchCondition[V]':
        return SwitchCondition(renaming.get(self.selector, self.selector),
                               tuple(h.relabel(renaming) for h in self.hands),
                               tuple(c.relabel(renaming) for c in self.chooses),
                               tuple(renaming.get(p, p) for p in self.arms_outside))

    def __repr__(self) -> str:
        return f'SwitchCondition({", ".join(map(repr, self.chooses))} by {self.selector})'


def is_switch(condition: object) -> bool:
    '''A switch: what `Switching` answers.'''
    return isinstance(condition, SwitchCondition)


# ----------------------------------------------------------------- violation finals

class ArmsUnlike(Violation):
    counts : tuple[tuple[Place, int], ...]
    error    = ValueError
    template = ('a switch chooses places among equally many arms, two or more; here '
                '(place, arms): {counts!r}')


class OutsideNoArm(Violation):
    places : tuple[Place, ...]
    error    = ValueError
    template = '{places!r} are in `arms_outside`, and are no arm of the switch'
