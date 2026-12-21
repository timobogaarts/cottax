'''
ConditionalNode combining a Condition with a Driver (implementing AbstractConditionalNode).
'''
import dataclasses
from collections.abc import Iterator
from itertools import chain
from dataclasses import field

from ..frozen import OrderedMap, Violation, name_of
from ..maths.definition import Renaming
from ..maths.kinds import AbstractConditionalNode
from ..maths.graph import Graph
from ..maths.places import Label, Place
from .condition import Condition
from .driver import ConditionItselfType, Driver, Role

def check_accepted(node: 'ConditionalNode') -> Iterator[Violation]:
    '''
    Driver accepts condition
    '''
    if (driver := node.driver) is None:
        return
    if not driver.family.accepts(node.condition):
        yield NotAccepted(repr(driver), node.condition, name_of(driver.family.accepts))


def check_roles_placed(node: 'ConditionalNode') -> Iterator[Violation]:
    '''
    The places of the driver of the node is consistent with the condition itself:
    each place maps 1-to-1 with the role.index(condition).
    '''
    if (driver := node.driver) is None:
        return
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
    The condition node: a condition, and the driver answering it. 
    """
    condition : Condition[V]    
    driver    : Driver[V] | None = field(default=None, kw_only=True)    

    checks = (check_accepted, check_roles_placed)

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

    @property
    def inside_readable_outside(self) -> bool:
        """The condition's: what its inside means once done, whatever drives it."""
        return self.condition.inside_readable_outside

    def places_for(self, role: type[Role]) -> dict[V | ConditionItselfType, V]:
        '''Mapping places of the role to places here (`{u: s_u, v: s_v}` for a start).'''
        if self.driver is None or role not in self.driver.places:
            raise RoleNotHeld(repr(self), role.__name__).raised
        return dict(zip(role.index(self.condition), self.driver.places[role]))

    def relabel(self, renaming: Renaming[V]) -> 'ConditionalNode[V]':
        """The condition and the driver renamed alike; the attributes kept."""
        return dataclasses.replace(
            self, condition=self.condition.relabel(renaming),
            driver=None if self.driver is None else self.driver.relabel(renaming))

    def __repr__(self) -> str:
        driver = '' if self.driver is None else f' by {self.driver!r}'
        return f'{self.condition!r}{driver}'

def drivers_in[N: Label, V: Place](graph: Graph[N, V]) -> OrderedMap[N, Driver[V]]:
    """Each driven condition node of `graph`, to its driver, in binding order."""
    return OrderedMap((n, c.driver) for n, c in graph.definitions_of(ConditionalNode).items()
                      if c.driver is not None)


def role_placements[N: Label, V: Place](graph: Graph[N, V], role: type[Role]
                                        ) -> tuple[tuple[V, N, V | ConditionItselfType], ...]:
    """
    For a particular role each place that has that role and the node that reads and owns it, 
    and the variable (or condition itself) it stands for.
    """
    return tuple((place, name, subject)
                 for name, driver in drivers_in(graph).items() if role in driver.places
                 for subject, place in graph[name].places_for(role).items())

# ----------------------------------------------------------------- violation finals
class NotAccepted(Violation):
    driver    : str
    problem   : object
    predicate : str
    error    = ValueError
    template = ('{driver} does not answer {problem!r}: its `accepts` is `{predicate}` -- the '
                'family is a recorded choice; `UnassignDriver` the node and `AssignDriver` another to change it')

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


class RoleNotHeld(Violation):
    node : str
    role : str
    error    = ValueError
    template = '{node} holds no {role}: its driver places no such role'
