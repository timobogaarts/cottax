'''
The plan's generic ops, each decided off the graph as it is when applied: renaming, cutting and
contraction, each one `Edit` stating the places it makes; and (node) attributes, composites over
primitives (`primitive_ops.py`).
'''

import dataclasses
from collections.abc import Iterator

from ..maths.definition import Attribute, NodeDefinition
from ..frozen import AbstractClassVar, OrderedMap, Violation, name_of, converted, as_ordered_map
from ..maths.dependencies import Dependencies
from ..maths.graph import Box, Graph, NotBound
from ..maths.mints import Copy, Mint
from ..maths.places import Label, Place
from ..maths.valid import Valid
from .edit import Edit
from .places import Derived, Relation, Wired
from .op import Composite, GraphOp, PrimitiveOp
from .primitive_ops import Replace


# ---------------------------------------------------------------- renaming

def check_renames_places_the_node_has(op: 'Rename', graph: Graph) -> Iterator[Violation]:
    '''A node only renames places it reads or owns.'''
    if op.node not in graph:
        yield NotBound(op.node)
        return
    node = graph[op.node]
    has  = set(node.reads) | set(node.owns)
    if missing := tuple(old for old, _ in op.onto if old not in has):
        yield NotRenamed(op.node, missing)


class Rename[N: Label, V: Place](PrimitiveOp[N, V]):
    """One node's places renamed by a mapping. A new place is a copy of the old one (what it
    carries, each kind's `Copy` answer says); one that exists has the old one wired onto it
    (it keeps its own, refusing a kind both carry differently)."""
    node : N
    onto : tuple[tuple[V, V], ...]
    """Old place -> the place to use instead. Pairs, since an op is a record and hashes."""
    checks_graph = (check_renames_places_the_node_has,)

    def _edit(self, graph: Graph[N, V]) -> Edit[N, V]:
        return Edit(redefine={self.node: graph[self.node].relabel(dict(self.onto))})

    def _places(self, graph: Graph[N, V]) -> dict[V, Relation[V]]:
        known = {*graph.variables, *graph.places}
        return {new: Wired(old) if new in known else Derived(old, Copy()) for old, new in self.onto}

    def _fresh(self, graph: Graph[N, V]) -> frozenset[V]:
        return frozenset()
    def __repr__(self) -> str:
        return (f'rename({self.node}: '
                + ', '.join(f'{o}->{n}' for o, n in self.onto) + ')')
# ---------------------------------------------------------------- Cutting
def check_copy_minted(op: 'Cut') -> Iterator[Violation]:
    '''The copy is named by a purpose: what it carries is that purpose's to say, and its
    name decodes back to what it copies.'''
    if not isinstance(op.copy_of, Mint):
        yield CopyNotMinted(op.var, name_of(op.copy_of))

def check_readers(op: 'Cut') -> Iterator[Violation]:
    '''A cut has readers; with none, nothing would read the copy.'''
    if not op.readers:
        yield NoReaders(op.var, op.copy)

def check_cuts_a_produced_place(op: 'Cut', graph: Graph) -> Iterator[Violation]:
    '''`var` is produced (a boundary input has nothing to close the cut against), and its
    copy is not in use (a second cut would add readers to the first copy).'''
    owners = Dependencies.of(graph).owner
    if op.var not in owners:
        yield NotProduced(op.var)
    elif op.copy in owners or op.copy in graph.readers:
        yield AlreadyCut(op.var, op.copy)

def check_readers_read_var(op: 'Cut', graph: Graph) -> Iterator[Violation]:
    '''Every reader reads `var`. Renaming on the producer would move the output instead.'''
    for r in op.readers:
        if r not in graph:
            yield NotBound(r)
    if off := tuple(r for r in op.readers if r in graph and op.var not in graph[r].reads):
        yield DoesNotRead(op.var, off)

class Cut[N: Label, V: Place](PrimitiveOp[N, V]):
    '''Make `readers` read a copy of `var`, made for the purpose `copy_of`. The producer and
    every other reader are untouched.'''

    var     : V
    readers : tuple[N, ...]
    copy_of : Mint
    needs        = Valid            # its checks read who produces `var`
    checks       = (check_copy_minted, check_readers)
    checks_graph = (check_cuts_a_produced_place, check_readers_read_var)

    @property
    def copy(self) -> V:
        '''The boundary variable `readers` end up reading.'''
        return self.copy_of(self.var)
    
    def _edit(self, graph: Graph[N, V]) -> Edit[N, V]:
        return Edit(redefine={r: graph[r].relabel({self.var: self.copy}) for r in self.readers})

    def _places(self, graph: Graph[N, V]) -> dict[V, Relation[V]]:
        return {self.copy: Derived(self.var, self.copy_of)}

    def _fresh(self, graph: Graph[N, V]) -> frozenset[V]:
        return frozenset()

    def __repr__(self) -> str:
        return f'cut({self.var}->{self.copy})'

# ---------------------------------------------------------------- Attributes

def check_sets_something(op: 'SetAttribute') -> Iterator[Violation]:
    if not op.values:
        yield NoAttributeNamed()

def check_settable(op: 'SetAttribute', graph: Graph) -> Iterator[Violation]:
    """No node carries one under that key already."""
    for node_name in op.values:
        if node_name not in graph:
            yield NotBound(node_name)
        elif op.kind in graph[node_name].attributes:
            yield AttributeAlreadySet(node_name, op.kind.__name__)


class SetAttribute[N: Label, V: Place](Composite[N, V]):
    """Set attribute kind for a set of nodes to some values."""

    kind   : AbstractClassVar[Attribute]
    values : OrderedMap[N, object]          = converted(as_ordered_map)
    checks = (check_sets_something,)
    checks_graph = (check_settable,)

    def _ops(self, graph: Graph[N, V]) -> tuple[GraphOp[N, V], ...]:
        return (Replace(OrderedMap(
            (name, dataclasses.replace(node := graph[name], attributes=node.attributes | {self.kind: value}))
            for name, value in self.values.items())),)
    
    def __repr__(self) -> str:
        return (f'{type(self).__name__.lower()}('
                + ', '.join(f'{n} <- {name_of(v)}' for n, v in self.values.items()) + ')')


def check_removes_something(op: 'RemoveAttribute') -> Iterator[Violation]:
    if not op.nodes:
        yield NoAttributeNamed()


def check_removable(op: 'RemoveAttribute', graph: Graph) -> Iterator[Violation]:
    """Each node carries one to take off."""
    for name in op.nodes:
        if name not in graph:
            yield NotBound(name)
        elif op.kind not in graph[name].attributes:
            yield AttributeNotSet(name, op.kind.__name__)

class RemoveAttribute[N: Label, V: Place](Composite[N, V]):
    """The inverse of `SetAttribute`."""

    kind  : AbstractClassVar[Attribute]
    nodes : tuple[N, ...]

    checks = (check_removes_something,)
    checks_graph = (check_removable,)

    def _ops(self, graph: Graph[N, V]) -> tuple[GraphOp[N, V], ...]:
        return (Replace(OrderedMap(
            (name, dataclasses.replace(node := graph[name], attributes=OrderedMap(
                (k, a) for k, a in node.attributes.items() if k is not self.kind)))
            for name in self.nodes)),)

    def __repr__(self) -> str:
        return f'{type(self).__name__.lower()}({", ".join(map(str, self.nodes))})'

# ---------------------------------------------------------------- contraction

class Contract[N: Label, V: Place](PrimitiveOp[N, V]):
    '''
    Blocks contracted into boxes, as a step of a plan: `Graph.contracted` as one edit.
    '''
    blocks : OrderedMap[N, tuple[N, ...]] = converted(as_ordered_map)
    box    : Box[N, V]

    def _edit(self, graph: Graph[N, V]) -> Edit[N, V]:
        '''Every pair touching a member unnested, the members not boxed removed, each box
        redefined where its name is bound and inserted where it is new.'''
        boxes   = graph.boxed(self.blocks, self.box)
        members = {m for order, _ in boxes.values() for m in order}
        return Edit(unnest=frozenset(i for i, o in graph.within.items() if i in members or o in members),
                    remove=frozenset(m for m in graph.nodes if m in members and m not in boxes),
                    redefine=OrderedMap((n, b) for n, (_, b) in boxes.items() if n in graph),
                    insert=OrderedMap((n, b) for n, (_, b) in boxes.items() if n not in graph))
    def _places(self, graph: Graph[N, V]) -> dict[V, Relation[V]]:  return {}
    def _fresh(self, graph: Graph[N, V]) -> frozenset[V]:             return frozenset()

    def __repr__(self) -> str:
        return 'contract(' + '; '.join(f'{n} <- {", ".join(map(str, ms))}'
                                       for n, ms in self.blocks.items()) + ')'


# ----------------------------------------------------------------- violation finals

class NoAttributeNamed(Violation):
    error    = ValueError
    template = 'names no node, so there is no attribute to set or take off'

class AttributeAlreadySet(Violation):
    node      : Label
    attribute : str
    error    = TypeError
    template = ('{node!r} already carries a {attribute} -- replacing one with another in silence '
                'is not an edit; take it off first')

class AttributeNotSet(Violation):
    node      : Label
    attribute : str
    error    = TypeError
    template = '{node!r} carries no {attribute}, so there is nothing to take off'

class NoReaders(Violation):
    var  : Place
    copy : Place
    error    = ValueError
    template = 'cut({var}): no readers, so {copy!r} would be a name nothing reads'

class CopyNotMinted(Violation):
    var     : Place
    copy_of : str
    error    = TypeError
    template = ('cut({var}): its copy is named by {copy_of}, not a `Mint`: a copy is made for a '
                'purpose, which says what it carries and decodes back to {var!r}')

class NotRenamed(Violation):
    node   : Label
    places : tuple[Place, ...]
    error    = KeyError
    template = '{node!r} neither reads nor owns {places!r}'

class NotProduced(Violation):
    var : Place
    error    = KeyError
    template = '{var!r} is not computed here, so there is nothing to cut'

class DoesNotRead(Violation):
    var   : Place
    nodes : tuple[Label, ...]
    error    = ValueError
    template = ('cut({var}): {nodes} do not read {var!r}, so there is no read to move onto the '
                'copy -- a cut\'s readers read the variable, and its producer stays as it is')

class AlreadyCut(Violation):
    var  : Place
    copy : Place
    error    = ValueError
    template = ('{var!r} is already cut: its copy {copy} exists. A variable is cut at '
                'most once -- two cuts would assume two values for one place. Cut with '
                'more readers at once to share a copy')
