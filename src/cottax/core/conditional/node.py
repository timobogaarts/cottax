'''
The condition node: a `Condition`, the value it states, and the `Driver` answering it. Above
the maths, which knows neither: every rule reads a node through `AbstractConditionalNode`'s
four names, and the driver's places are in them.
'''

import dataclasses
from collections.abc import Iterator
from itertools import chain
from dataclasses import field

from ..frozen import Violation, name_of
from ..maths.definition import Renaming
from ..maths.kinds import AbstractConditionalNode
from ..maths.places import Place
from .condition import Condition
from .driver import Driver, Role


def check_driver_fits(node: 'ConditionalNode') -> Iterator[Violation]:
    '''The driver fits the condition it is on: its family accepts it, and each role sits at
    as many places as the role's `index` has entries on it. A node whose driver does not fit
    is never a meaningful state, so it is never built. Asked after the place rules.'''
    if (driver := node.driver) is None:
        return
    if not driver.family.accepts(node.condition):
        yield NotAccepted(repr(driver), node.condition, name_of(driver.family.accepts))
    for role, places in driver.places.items():
        subjects = role.index(node.condition)
        if len(set(subjects)) != len(subjects):
            yield IndexRepeats(role.__name__, subjects)
        elif len(places) != len(subjects):
            yield RoleMisplaced(role.__name__, len(subjects), places)


def _flat[V](by_role) -> tuple[V, ...]:
    '''The places of each role, one role after another.'''
    return tuple(chain.from_iterable(by_role.values()))

class ConditionalNode[V: Place](AbstractConditionalNode[V]):
    """
    The condition node: a condition, and the driver answering it. Final: a kind of
    condition is a `Condition`, not a node class. Its rules: a node's place rules over the
    four names, then that the driver fits the condition (`check_driver_fits`).
    """

    condition : Condition[V]
    """What it states."""
    driver    : 'Driver[V] | None' = field(default=None, kw_only=True)
    """What answers it: what it takes is read outside, what it reports owned outside. A
    field, since its places are edges; kept apart from the condition, since the driver is
    judged against the condition alone and taken off again (`Undrive`)."""

    checks = (check_driver_fits,)

    @property
    def owns_inside(self) -> tuple[V, ...]:   return self.condition.owns_inside
    @property
    def reads_inside(self) -> tuple[V, ...]:  return self.condition.reads_inside
    @property
    def reads_outside(self) -> tuple[V, ...]:
        """The condition's, then the places of its driver's data."""
        return self.condition.reads_outside + (() if self.driver is None else _flat(self.driver.data))
    @property
    def owns_outside(self) -> tuple[V, ...]:
        """The condition's, then the places of its driver's reports."""
        return self.condition.owns_outside + (() if self.driver is None else _flat(self.driver.reports))

    def places_for(self, role: type[Role]) -> dict[V | None, V] | None:
        '''What each place of `role` stands for on its condition, to the place (`{u: s_u, v:
        s_v}` for a start); `None` where it holds no `role`.'''
        if self.driver is None or role not in self.driver.places:
            return None
        return dict(zip(role.index(self.condition), self.driver.places[role]))

    def relabel(self, renaming: Renaming[V]) -> 'ConditionalNode[V]':
        """The condition and the driver renamed alike; the attributes kept."""
        return dataclasses.replace(
            self, condition=self.condition.relabel(renaming),
            driver=None if self.driver is None else self.driver.relabel(renaming))

    def __repr__(self) -> str:
        driver = '' if self.driver is None else f' by {self.driver!r}'
        return f'{self.condition!r}{driver}'


def kind_of(node: object) -> object:
    """What a node is answered by: a condition node's condition, any other node itself."""
    return node.condition if isinstance(node, ConditionalNode) else node


def is_driven(node: object) -> bool:
    """A condition node carrying a driver."""
    return isinstance(node, ConditionalNode) and node.driver is not None


# ----------------------------------------------------------------- violation finals

class NotAccepted(Violation):
    driver    : str
    problem   : object
    predicate : str
    error    = ValueError
    template = ('{driver} does not answer {problem!r}: its `accepts` is `{predicate}` -- the '
                'family is a recorded choice; `Reassign` the node to another to change it')





class IndexRepeats(Violation):
    role     : str
    subjects : tuple
    error    = ValueError
    template = ('{role} stands for {subjects!r} on this node, an entry twice: a place stands '
                'for one thing')


class RoleMisplaced(Violation):
    role   : str
    wanted : int
    places : tuple
    error    = ValueError
    template = '{role} sits at {places!r}, but takes {wanted} on this node'
