'''Every refusal kind the maths, the plan and the condition node define, for a study
matching a refusal by kind.'''

from .maths.definition import (
    OwnInsideRead, OwnsNested, OwnsTwice, ReadInsideOwn,
    ReadsOwn,
)
from .maths.answers import NothingToAsk
from .maths.executable import (
    Constant, InsideReadOutside, NoEncloser, OutsideCycle, OwnReadInsideCycle, ReadInsideCycle,
    RequirementUnanswered, SeveralOutermost, StillCyclic, Unreachable,
)
from .maths.valid import (
    OwnAroundOwner, OwnedTwice, OwnerInsideRead, OwnInsideOwner, ReadInsideOwner,
)
from .maths.kinds import OwnsNothing, ReadOnBothSides, StatesNothing
from .maths.valid import EndOwnsNothingInside, NestingLoop, SelfNested, Unbound
from .plan.primitive_ops import (
    MadeNotHeld, NoPlaceNamed, PlaceAttributeAlreadySet, PlaceAttributeNotSet, PlaceUnknown, Stranded,
)
from .plan.composite_ops import (
    AlreadyCut, AttributeAlreadySet, AttributeNotSet,
    DoesNotRead, KeepsNothing, KeepsUncomputed, NoAttributeNamed, NoReaders, NotProduced, NotRenamed,
)
from .conditional.ops import OwnsInsideDriven, OwnsInsideNotAChoice
from .conditional.driver import (
    DataNeeds, NeedNotListed, NeedsNotData, NotARole, NotNamed, RoleHoldsFields, RoleListedTwice, RoleMissing,
    RoleUnfinished, RequiresAReport,
)
from .conditional.node import IndexRepeats, NotAccepted, RoleMisplaced, RoleNotHeld
from .conditional.ops import DrivenTwice, NotAConditionalNode, NotDriven, SubjectUnplaced
from .conditional.proof import Undriven
from .maths.graph import BlockTooSmall, NameTaken, NodeInTwoBlocks, NotBound
from .plan.edit import AlreadyNested, FactsUnaccounted, NamedTwice, NotNested
from .plan.places import WiredDiffer

__all__ = [
    'OwnInsideRead', 'OwnsNested', 'OwnsTwice', 'ReadInsideOwn', 'ReadsOwn',
    'NothingToAsk',
    'Constant', 'InsideReadOutside', 'NoEncloser', 'OutsideCycle', 'OwnReadInsideCycle', 'ReadInsideCycle',
    'RequirementUnanswered', 'SeveralOutermost', 'StillCyclic',
    'OwnAroundOwner', 'OwnedTwice', 'OwnerInsideRead', 'OwnInsideOwner', 'ReadInsideOwner',
    'OwnsNothing', 'ReadOnBothSides', 'StatesNothing',
    'BlockTooSmall', 'NestingLoop', 'NodeInTwoBlocks', 'EndOwnsNothingInside',
    'SelfNested', 'Unbound', 'Unreachable',
    'AlreadyCut', 'Stranded', 'MadeNotHeld', 'DoesNotRead', 'NoReaders', 'NotProduced', 'NotRenamed', 'KeepsNothing', 'KeepsUncomputed',
    'OwnsInsideDriven', 'OwnsInsideNotAChoice',
    'DataNeeds', 'IndexRepeats', 'NeedsNotData', 'NotAccepted', 'NotNamed',
    'NeedNotListed', 'RoleListedTwice', 'RoleMisplaced', 'RoleMissing', 'RoleNotHeld', 'RoleUnfinished', 'RequiresAReport',
    'DrivenTwice', 'SubjectUnplaced', 'NotARole', 'RoleHoldsFields', 'NotAConditionalNode', 'NotDriven', 'Undriven',
    'AttributeAlreadySet', 'AttributeNotSet', 'NoAttributeNamed',
    'AlreadyNested', 'NameTaken', 'NamedTwice', 'NotBound', 'NotNested',
    'FactsUnaccounted', 'WiredDiffer',
    'NoPlaceNamed', 'PlaceUnknown', 'PlaceAttributeAlreadySet', 'PlaceAttributeNotSet',
]
