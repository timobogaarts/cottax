'''
Edits over a Graph. 

- Edits are the atomic: changed bindings and nestings
- GraphOps provide conditional edits depending on the graph (and checks that they are valid as intended)
- Plan is record of a base graph + applied ops.
'''

from .edit import Edit
from .places import Derivation, Derived, Fresh, Moved, Wired, Wiring, resolved, unresolved
from .op import Composite, GraphOp, PrimitiveOp, in_turn
from .plan import Plan
from .primitive_ops import Delete, Insert, Nest, RemovePlaceAttribute, Replace, SetPlaceAttribute, Unnest
from .composite_ops import Contract, Cut, Prune, RemoveAttribute, Rename, SetAttribute
