r'''
The core, in layers, each importing only those before it:

frozen/        the frozen values, what a check yields, answers
maths/         the graph, and what can be said of it alone: places, node definitions, the
               two kinds as the rules read them, the stored graph, the rule groups, the
               dependency and nesting views, the executable proof, the steps; beside them
               the mints (an optional capability of the places) and the answers for a graph
plan/          edits of a graph, as records
conditional/   the condition node: a condition, the driver answering it, assigning one
implementation/   what runs a node: implementations
valued         values on the graph's inputs: `Value`, `Valued`, `WithValues` (over the door)

`from cottax.core import X` is the names of `maths/` (its mints and answers too), `plan/` and `conditional/`, and
`frozen`'s `Violation`, `first`, `violations`; the driver's vocabulary (`conditional/`) and
`implementation/` and `valued` are imported from their own doors.
'''

from .frozen import Violation, first, violations
from .maths import (
    Label, Place, PlaceOfNode, PlaceToPlace, comparable, comparables_in,
    NodeDefinition, Renaming, relabelled, Attribute, Attributes,
    AbstractConditionalNode, FunctionalNode, enclosers, owns_inside,
    Graph, View, Box,
    Rules, per_node_check,
    Dependencies, Valid, ValidDependencies, ValidNesting, Nesting, Executable, body, outline,
    Enclosed, Run, Schedule, Step,
)
from .maths.mints import Closure, Copy, Initial, Mint, Minting, mint_of, minted, unminted
from .maths.answers import answer_for_labels, answer_for_places
from .plan import (
    Plan, GraphOp, PrimitiveOp, Composite, Edit, in_turn,
    Contract, Cut, Delete, Insert, Nest, Prune, Rename, Replace, SetAttribute, RemoveAttribute, Unnest,
    SetPlaceAttribute, RemovePlaceAttribute,
)
from .conditional import (
    ChoosesUnknowns, Condition, ConditionalNode, SetOwnsInside, drivers_in,
)
