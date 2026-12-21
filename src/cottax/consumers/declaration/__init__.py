'''
Declaring a model: functions wrapped where they are written or used, and the nodes they
declare. A value written where a place is due becomes a boundary input carrying it (`Value`),
and a fact written on a node or a variable becomes its attribute.
'''

from .interface_types import Description, Explicit, Unimplemented
from .conventions import Conventions, ParameterReads, Shipped, per_place_of, term_of
from .declared import declare, loose_at

__all__ = [
    'Conventions', 'Shipped', 'ParameterReads', 'term_of', 'per_place_of',
    'Description', 'Unimplemented', 'Explicit', 'declare', 'loose_at',
]
