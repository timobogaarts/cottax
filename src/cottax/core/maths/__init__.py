r'''
The mathematics: the graph, and what can be said of it alone -- what a well-formed one is,
said without naming a concrete type. No edit of one (`plan/`), and no concrete condition
node (`conditional/`): a condition node is read through `AbstractConditionalNode`'s names.

Dependency:

places      frozen/          (places: Place, Label, PlaceToPlace, the prefix order;
 ||          ||               frozen/: the frozen values, what a check yields, `remembered`)
 \/          \/
definition <-'               (NodeDefinition; Attribute(s), what a node or a place carries)
 ||
 \/
kinds                        (FunctionalNode; AbstractConditionalNode, what every rule reads
 ||                           of a condition node: its four names)
 \/
graph                        (Graph, the one stored graph: definitions, `within` and `places`, checked
 ||                           at nothing; what is read off the bindings)
 \/
rules                        (Rules, per_node_check: what is proved of a graph, as classes;
 ||                           Group.check / Group.prove, the answer remembered on the graph)
 \/
valid                        (Valid: ValidNesting, the nesting's three rules, and
 ||                           ValidDependencies, the bindings' two -- each view asks its own)
 \/
dependencies                 (`Dependencies.of(graph)`, the view of the owner, edges, components,
 ||                           order, reachability)
 \/
nesting                      (`Nesting.of(graph)`, the view of the outermost enclosers, what each
 ||                           is nested in, its cycle and interior)
 \/
executable                   (the structural proof, a group implying Valid: cycles,
 ||                           enclosers, and every encloser's edges against its cycle; outline)
 \/
steps                        (`Schedule.of(graph)`, the view of the steps in order: a Run per
                              node, an Enclosed per cycle, holding its interior's schedule)

Beside the chain, each over what it names:
mints     (over places: an optional capability -- a purpose a name is derived for, `Mint`,
           and how a class of names wears one, `Minting`)
answers   (over graph: the one `Answer` for a graph, by its place class or its label class)

'''

from .places import (
    Label, Place, PlaceOfNode, PlaceToPlace, comparable, comparables_in,
)
from .definition import (
    Attribute, Attributes, NodeDefinition, Renaming, relabelled,
)
from .kinds import AbstractConditionalNode, FunctionalNode, enclosers, owns_inside
from .graph import Box, Graph, View
from .rules import Rules, per_node_check
from .valid import Valid, ValidDependencies, ValidNesting
from .dependencies import Dependencies
from .nesting import Nesting
from .executable import Executable, body, outline
from .steps import Enclosed, Run, Schedule, Step
from .mints import Closure, Copy, Initial, Mint, Minting, mint_of, minted, unminted
from .answers import answer_for_labels, answer_for_places
