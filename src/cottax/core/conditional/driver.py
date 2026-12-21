'''
Driver:
- Roles of additional data a driver takes in or outputs [types]
- Driver families (particular acceptance condition & required/optional I/O) [types].
- Driver itself (mapping roles to places; and thus picking the actual roles) [actually instantiated]

We cannot really get away with less than this: 
- you always need to know which additional driver I/O is input and what it needs beyond that (Roles)
- to avoid a instantiating a driver type for every backend choice & set of options, you need a generic DriverFamily
- to then pick particular options and assign places to that, you need the Driver.
'''
import dataclasses
import inspect
from abc import abstractmethod
from collections.abc import Callable, Iterable, Iterator
from enum import Enum
from typing import ClassVar

from ..frozen import AbstractClassVar, Frozen, Marker, OrderedMap, Violation, converted, as_ordered_map
from ..maths import Mint, Place, Renaming, relabelled
from .condition import Condition

# ---------------------------------------------------------------- roles
class Side(Enum):
    '''Inside or outside cycle Role'''
    IN  = 'in'    
    OUT = 'out'    

def is_role(r: object) -> bool:
    '''A role that can be placed: its side bound on a level implementing `index`.'''
    return isinstance(r, type) and issubclass(r, Role) and not inspect.isabstract(r)

def check_role(role: 'type[Role]') -> Iterator[Violation]:
    '''
    Checks whether its needs are (1) IN type Roles and (2) it does not have needs if it is an input.
    '''
    if stray := tuple(getattr(r, '__name__', repr(r)) for r in role.needs
                      if not (is_role(r) and r.side is Side.IN)):
        yield NeedsNotData(role.__name__, stray)
    elif role.needs and role.side is Side.IN:
        yield DataNeeds(role.__name__)

class ConditionItself(Marker):
    '''What a place stands for when it stands for no unknown: the condition as a whole.'''

type ConditionItselfType = type[ConditionItself]
'''The type of `ConditionItself`, for annotations: the class is the value.'''

def check_role_holds_nothing(role: 'type[Role]') -> Iterator[Violation]:
    '''A role holds no field: a driver keys its places by the role's class, so two of its
    values must be one purpose.'''
    if held := tuple(f.name for f in dataclasses.fields(role)):
        yield RoleHoldsFields(role.__name__, held)

class Role(Mint):
    '''
    A role type, and the purpose its places are made for: `Start()(x)` is `^start.x`. Every
    role is a `Mint`; not every mint is a role. Used as a class (a driver's places are keyed
    by it), and called as its value to name a place.
    '''
    side  : AbstractClassVar[Side]
    needs : ClassVar[tuple[type['Role'], ...]] = ()
    '''The data that it needs: a trajectory sampled at given times needs those times.'''

    class_checks = (check_role, check_role_holds_nothing)

    @classmethod
    @abstractmethod
    def index[V: Place](cls, condition: Condition[V]) -> tuple[V | ConditionItselfType, ...]:
        '''What each of its places is related to on a Condition: either the Condition itself (`ConditionItself`)
          or a set of places on that Condition (e.g. its unknowns or its relations)'''
class PerUnknown(Role):
    '''One place per unknown (e.g. where each starts)'''
    @classmethod
    def index[V: Place](cls, condition: Condition[V]) -> tuple[V | ConditionItselfType, ...]:
        return condition.owns_inside

class PerCondition(Role):
    '''One place for the condition as a whole (e.g. a tolerance, the steps taken).'''
    @classmethod
    def index[V: Place](cls, condition: Condition[V]) -> tuple[V | ConditionItselfType, ...]:
        return (ConditionItself,)

# ---------------------------------------------------------------- the family

def check_family(family: 'type[DriverFamily]') -> Iterator[Violation]:
    '''
    - All roles are not abstract
    - No roles are listed twice
    - All roles always required are input-type roles.
    - Every role a listed role needs is listed too.
    '''
    named = (*family.requires, *family.optional)
    if unfinished := tuple(getattr(r, '__name__', repr(r)) for r in named if not is_role(r)):
        yield RoleUnfinished(family.__name__, unfinished)
        return
    if twice := tuple(dict.fromkeys(r.__name__ for r in named if named.count(r) > 1)):
        yield RoleListedTwice(family.__name__, twice)
    if reports := tuple(r.__name__ for r in family.requires if r.side is not Side.IN):
        yield RequiresAReport(family.__name__, reports)
    if unlisted := tuple(dict.fromkeys(n.__name__ for r in named for n in r.needs if n not in named)):
        yield NeedNotListed(family.__name__, unlisted)

class DriverFamily(Marker):
    '''
    Family of drivers.

    - whether it accepts a particular condition (callable)
    - what additional input it always needs (e.g. initial values)
    - optional I/O (e.g. reporting or scaling)
    '''
    accepts  : AbstractClassVar[Callable[[Condition], bool]]    
    requires : ClassVar[tuple[type[Role], ...]] = ()    
    optional : ClassVar[tuple[type[Role], ...]] = ()    

    class_checks = (check_family,)

    @classmethod
    def roles(cls) -> tuple[type[Role], ...]:
        '''Every possible role in the family: what it requires, then what is optional.'''
        return (*cls.requires, *cls.optional)

def _with_needs(roles: Iterable[type[Role]]) -> tuple[type[Role], ...]:
    return tuple(dict.fromkeys(r for role in roles for r in (role, *role.needs)))

# ---------------------------------------------------------------- the choice
def check_optional_listed(choice: 'DriverChoice') -> Iterator[Violation]:
    '''Each option chosen is one the family lists as optional.'''
    if stray := tuple(r.__name__ for r in choice.optional if r not in choice.family.optional):
        yield NotNamed(choice.family.__name__, stray)


class DriverChoice(Frozen):
    '''
    A family with its options chosen: what a driver will be before its places are known.
    '''
    family   : type[DriverFamily]
    optional : tuple[type[Role], ...] = ()    

    checks = (check_optional_listed,)

    @property
    def roles(self) -> tuple[type[Role], ...]:        
        wanted = set(_with_needs((*self.family.requires, *self.optional)))
        return tuple(r for r in self.family.roles() if r in wanted)

    def __repr__(self) -> str:
        return f'{self.family.__name__}({", ".join(r.__name__ for r in self.optional)})'

# ---------------------------------------------------------------- the driver
def check_roles_chosen(d: 'Driver') -> Iterator[Violation]:
    '''
    Checks that:
    - All roles held are listed by the family (required or optional)
    - All required roles, and the needs of every listed role held, are held
    '''
    if extra := tuple(r.__name__ for r in d.places if is_role(r) and r not in d.family.roles()):
        yield NotNamed(repr(d), extra)
    if missing := tuple(r.__name__ for r in d.choice.roles if r not in d.places):
        yield RoleMissing(repr(d), missing)

def check_places_keyed_by_roles(d: 'Driver') -> Iterator[Violation]:
    '''Each key is a role class: a role's value (`Start()`) is the purpose naming its places,
    not the role.'''
    if stray := tuple(repr(r) for r in d.places if not is_role(r)):
        yield NotARole(repr(d), stray)

class Driver[V: Place](Frozen):
    '''
    Driver with the roles chosen from a DriverFamily.        
    '''

    family : type[DriverFamily]
    places : OrderedMap[type[Role], tuple[V, ...]] = converted(as_ordered_map, default={})    

    checks = (check_places_keyed_by_roles, check_roles_chosen)

    @property
    def choice(self) -> DriverChoice:        
        return DriverChoice(self.family, tuple(r for r in self.places if is_role(r) and r in self.family.optional))

    @property
    def data(self) -> OrderedMap[type[Role], tuple[V, ...]]:
        '''Input places per role'''
        return OrderedMap((r, ps) for r, ps in self.places.items() if r.side is Side.IN)

    @property
    def reports(self) -> OrderedMap[type[Role], tuple[V, ...]]:
        '''Output places per role'''
        return OrderedMap((r, ps) for r, ps in self.places.items() if r.side is Side.OUT)

    def relabel(self, renaming: Renaming[V]) -> 'Driver[V]':
        return dataclasses.replace(self, places=OrderedMap(
            (r, relabelled(ps, renaming)) for r, ps in self.places.items()))

    def __repr__(self) -> str:
        return self.family.__name__


# ----------------------------------------------------------------- violation finals

class NotNamed(Violation):
    driver : str
    roles  : tuple
    error    = ValueError
    template = ('{driver} is handed {roles!r}, which its family neither requires, '
                'lists as optional, nor needs for what it is asked')


class RoleMissing(Violation):
    driver : str
    roles  : tuple
    error    = ValueError
    template = '{driver} must be given {roles!r}, and is not'


class RoleUnfinished(Violation):
    owner : str
    roles : tuple
    error    = TypeError
    template = ('{owner} names {roles!r}, which are no concrete role: a role binds `side` on a '
                'level implementing `index` (`PerUnknown`, `PerCondition`)')


class NeedsNotData(Violation):
    role  : str
    roles : tuple
    error    = TypeError
    template = '{role} needs {roles!r}, which are no concrete data role'


class DataNeeds(Violation):
    role  : str
    error    = TypeError
    template = '{role} is data and needs more: only a report brings data with it'


class RequiresAReport(Violation):
    family : str
    roles  : tuple
    error    = TypeError
    template = '{family} requires {roles!r}, which are reports: a family requires data only; a report is optional'


class RoleListedTwice(Violation):
    family : str
    roles  : tuple
    error    = TypeError
    template = '{family} names {roles!r} twice'


class NeedNotListed(Violation):
    family : str
    roles  : tuple
    error    = TypeError
    template = ('{family} names roles needing {roles!r}, which it does not list: list them as '
                'optional (or required)')


class RoleHoldsFields(Violation):
    role   : str
    fields : tuple
    error    = TypeError
    template = ('{role} holds {fields!r}: a role is a class a driver keys its places by, and '
                'the purpose naming them, so it holds nothing')


class NotARole(Violation):
    driver : str
    keys   : tuple
    error    = TypeError
    template = ('{driver} is keyed by {keys!r}, which are not role classes: key it by the '
                'role (`Start`), not its value (`Start()`)')
