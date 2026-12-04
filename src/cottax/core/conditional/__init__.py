r'''
Conditional node with a Condition (algebraic, ode, etc.) and a Driver (which checks if it fits the Condition).

Dependency:

condition                        (Condition, the value a node states)
 ||
 \/
driver                           (Role, Side, ConditionItself, DriverFamily, Driver)
 ||
 \/
node                             (ConditionalNode, its driver fitting it among its rules:
 ||                               check_accepted, check_roles_placed; drivers_in,
 ||                               role_placements)
 ||---------------------------------------
 \/                     \/               \/
ops                    roles            proof
(the driver: Assign /  (Start / Steps,  (Driven, every problem
 AssignByRule /         the shipped      driven -- what an export
 Undrive; PlaceRule;    roles)           reads)
 what it owns inside:
 SetOwnsInside)

The front door `cottax.core` gives the node, its condition and `SetOwnsInside`; the driver's
vocabulary is imported from here.
'''

from .condition import ChoosesUnknowns, Condition
from .driver import ConditionItself, ConditionItselfType, Driver, DriverChoice, DriverFamily, PerCondition, PerUnknown, Role, Side
from .node import ConditionalNode, check_accepted, check_roles_placed, drivers_in, role_placements
from .ops import Assign, AssignByRule, PlaceRule, SetOwnsInside, Undrive
from .roles import Start, Steps
from .proof import Driven, DrivenNodes

__all__ = [
    'ChoosesUnknowns', 'Condition', 'ConditionalNode', 'drivers_in', 'SetOwnsInside',
    'ConditionItself', 'ConditionItselfType', 'Driver', 'DriverChoice', 'DriverFamily', 'PerCondition', 'PerUnknown', 'Role', 'Side',
    'Assign', 'AssignByRule', 'PlaceRule', 'Undrive',
    'Start', 'Steps', 'role_placements',
    'Driven', 'DrivenNodes', 'check_accepted', 'check_roles_placed',
]
