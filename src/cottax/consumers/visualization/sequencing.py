'''
How a graph is read for a drawing: each strongly connected component as what it is
(`entries`), the rings a drawing draws (`walk`), and an order for its diagonal (`sequence`).
A graph that cannot be scheduled still has entries, so it is still drawn, its nestings
included.
'''

from collections.abc import Iterator, Mapping, Sequence
from functools import cached_property

from ...core.frozen import AbstractVar, Frozen, OrderedMap
from ...core import AbstractConditionalNode, FunctionalNode, Plan, Label, Graph, body, Dependencies, Nesting
from .lookup import sections


def graph_drawn(handed: Graph | Plan) -> Graph:
    '''The graph a drawing draws of what it is handed: a `Plan`'s graph, or the graph
    itself.'''
    if isinstance(handed, Plan):
        return handed.graph
    if isinstance(handed, Graph):
        return handed
    raise TypeError(f'a drawing draws a Graph or a Plan; got {type(handed).__name__}')


def coarsened(graph: Graph, blocks: Mapping[Label, Sequence[Label]], *, partly: bool = False) -> Graph:
    '''
    `graph` with each block drawn as one node that runs (`Graph.contracted`), for a picture
    only: what a block computes for itself alone is left out.

    Args:
        blocks: box name -> the nodes in it, a problem bringing all that is inside it.
        partly: leave out what `graph` does not have, and a block of fewer than two nodes
            with it: an earlier graph of a plan.

    Refuses:
        what `Graph.contracted` does, a node not bound among them, unless `partly`.
    '''
    def whole(name: Label) -> tuple[Label, ...]:
        node = graph.definitions.get(name)
        return (Nesting.of(graph).cycle_of(name)
                if isinstance(node, AbstractConditionalNode) and node.owns_inside else (name,))

    members = {box: tuple(dict.fromkeys(m for n in names for m in whole(n)))
               for box, names in blocks.items()}
    if partly:
        members = {box: kept for box, ms in members.items()
                   if len(kept := tuple(m for m in ms if m in graph)) > 1}

    def box(inside: tuple[Label, ...], reads: tuple, owns: tuple) -> FunctionalNode:
        here, there = set(inside), set()
        for n in graph.nodes:
            if n not in here:
                there.update(graph[n].reads)
        used = {v for n in inside for v in graph[n].reads}
        return FunctionalNode(reads, tuple(v for v in owns if v in there or v not in used))
    return graph.contracted(members, box) if members else graph


# ---------------------------------------------------------------- what a component is

class Entry(Frozen):
    '''
    One strongly connected component of a graph -- a cycle, or a node on none -- as a
    drawing reads it, its kind the final (`Run`, `Cycle`, `Solve`, `Unresolved`). Built by
    `entries`.
    '''
    subgraph : Graph
    held     : AbstractVar[Graph | None]
    '''The part of the component drawn inside its ring and read as a graph of its own (its
    own entries, its own order); the nodes not in it are drawn on the ring itself. `None`
    where the component is drawn whole.'''

    @property
    def nodes(self) -> tuple[Label, ...]:
        '''The component, in the graph's binding order.'''
        return self.subgraph.nodes


class Run(Entry):
    '''One node, no problem: it runs.'''
    held = None


class Cycle(Entry):
    '''A cycle with no problem on it: nothing iterates it.'''
    held = None


class Solve(Entry):
    '''
    A component with exactly one outermost problem, which answers it. Inside its ring is
    its interior, the component without that problem (`Graph.interior`), where the
    problem's children are the outermost problems.
    '''
    problem  : Label
    interior : Graph

    @property
    def held(self) -> Graph:
        return self.interior

    @cached_property
    def parts(self) -> tuple['Part', ...]:
        '''What its problem's drawing says its interior falls into (`InsideDrawing`).'''
        return tuple(Part(self.interior.subgraph(s.nodes), self.problem, s.label)
                     for s in sections(self.subgraph[self.problem], self.interior))


class Part(Entry):
    '''A part of `problem`'s interior its drawing rings apart, no component: an arm of a
    switch.'''
    problem : Label
    label   : str

    @property
    def held(self) -> Graph:
        return self.subgraph


class Unresolved(Entry):
    '''
    A cycle with several outermost problems: no single problem answers it, so it is drawn as
    one grey ring until a `Nest` or a `Combine` decides which does.
    '''
    problems : tuple[Label, ...]

    @cached_property
    def held(self) -> Graph | None:
        '''
        The rest of the cycle once some of its outermost problems are removed. Those removed
        are drawn on the grey ring itself, and what they own is an input to the rest, so the
        cycles through them are broken and the rings inside can be drawn. Removed are the
        leaves among them (no children), so a problem with children keeps its ring; where
        none is a leaf, all of them, so their children keep theirs. A parent-child link whose
        cycle ran only through a removed problem stays, inert: its ends fall into different
        components of the rest, so nothing rings it. `None` where nothing is nested: the
        cycle is drawn whole.
        '''
        links = self.subgraph.within
        if not links:
            return None
        parents = set(links.values())
        removed = {p for p in self.problems if p not in parents} or set(self.problems)
        return self.subgraph.subgraph(n for n in self.nodes if n not in removed)


def entries(g: Graph) -> tuple[Entry, ...]:
    '''
    Each component of `g` as an `Entry`, in dependency order, the members of each in
    binding order.
    '''
    out : list[Entry] = []
    for component in Dependencies.of(g).components:
        sub   = g.subgraph(component)
        found = Nesting.of(sub).outermost
        if len(found) > 1:
            out.append(Unresolved(sub, found))
        elif found:
            problem, = found
            out.append(Solve(sub, problem, Nesting.of(sub).interior(problem)))
        else:
            # a component of one node is acyclic (a node may not read what it owns);
            # of more it is a cycle, exactly
            out.append((Run if len(component) == 1 else Cycle)(sub))
    return tuple(out)


def _parts(entry: Entry) -> tuple[Part, ...]:
    '''The parts a solve's interior falls into; none for any other entry.'''
    return entry.parts if isinstance(entry, Solve) else ()


class Block(Frozen):
    '''
    One entry as a drawing rings it, the number of rings around it (`depth`; a grey ring
    counts, so a problem with no parent may sit one ring in), how many of those are solved
    (`level`: all but the parts', which is what a band's shade says), and whether it is `unsettled`:
    a `Solve` on a cycle whose problem is one of the outermost problems of the grey ring
    directly around it. Its ring could run as it stands, but its problem's place is part of
    that ring's open nesting decision, so it is drawn grey with a closed contour.
    '''
    entry     : Entry
    depth     : int
    level     : int
    unsettled : bool

    @property
    def nodes(self) -> tuple[Label, ...]:
        return self.entry.nodes

    @property
    def held(self) -> Graph | None:
        '''What is ringed inside it: the entry's `held` where that holds a problem or falls
        into parts, else `None`, so a solve whose interior does neither rings nothing inside.'''
        held = self.entry.held
        return held if held is not None and (
            held.definitions_of(AbstractConditionalNode) or _parts(self.entry)) else None

    @property
    def part(self) -> Part | None:
        '''The part it rings, `None` for a block that is a component.'''
        return self.entry if isinstance(self.entry, Part) else None

    @property
    def problem(self) -> Label | None:
        '''The problem answered at this block's level, or `None`.'''
        return self.entry.problem if isinstance(self.entry, Solve) else None

    @property
    def solved(self) -> bool:
        '''Whether it contains a cycle: a solve ring, else a run.'''
        return not Dependencies.of(self.entry.subgraph).is_acyclic


def walk(graph: Graph) -> tuple[Block, ...]:
    '''
    Every block a drawing rings, at every depth: the graph's entries, each followed by the
    blocks of what it holds, so an inner ring comes after (paints over) the ring around it.
    '''
    def blocks(g: Graph, depth: int, level: int, open_: tuple[Label, ...]) -> Iterator[Block]:
        # `open_`: the outermost problems of the grey ring directly around `g`, if any
        for entry in entries(g):
            ringed = isinstance(entry, Solve) and not Dependencies.of(entry.subgraph).is_acyclic
            block  = Block(entry, depth, level, ringed and entry.problem in open_)
            yield block
            for part in _parts(entry):
                yield (ring := Block(part, depth + 1, level, False))
                if ring.held is not None:
                    yield from blocks(ring.held, depth + 2, level + 1, ())
            if block.held is not None and not _parts(entry):
                yield from blocks(block.held, depth + 1, level + 1,
                                  entry.problems if isinstance(entry, Unresolved) else ())
    return tuple(blocks(graph, 0, 0, ()))


# ---------------------------------------------------------------- the order

def draws_feedback(order: Sequence[Label], subgraph: Graph) -> bool:
    '''
    Whether some node in `order` reads a variable a later one owns: an edge drawn above
    the diagonal.
    '''
    at, owners = {name: i for i, name in enumerate(order)}, Dependencies.of(subgraph).owner
    return any(at[owner] > i
               for i, name in enumerate(order)
               for var in subgraph[name].reads
               if (owner := owners.get(var)) is not None)


def sequence(graph: Graph) -> tuple[Label, ...]:
    '''
    The graph's nodes in an order for one diagonal, entry by entry in dependency order. An
    entry holding something (`Entry.held`): the nodes drawn on its ring first (a `Solve`'s
    problem, an `Unresolved`'s removed problems), in binding order, then what it holds,
    sequenced the same way, part by part where it falls into parts. Any other: its problems in binding order, then its body as bound
    unless that draws feedback, else in `components_order` (defined on a cycle too). So each
    ring is one contiguous stretch, and the only edges left above the diagonal run through a
    problem, or are a cycle no problem closes.
    '''
    out : list[Label] = []
    for entry in entries(graph):
        if entry.held is not None:
            out.extend(n for n in entry.nodes if n not in entry.held)
            for held in (p.held for p in _parts(entry)) if _parts(entry) else (entry.held,):
                out.extend(sequence(held))
        else:
            sub          = entry.subgraph
            body_graph   = body(sub)
            outside_body = [n for n in entry.nodes if n not in body_graph.definitions]
            order        = [n for n in entry.nodes if n in body_graph.definitions]
            if order and draws_feedback(order, body_graph):
                order = list(Dependencies.of(body_graph).components_order)
            out.extend((*outside_body, *order))
    return tuple(out)


def ordered_graph(handed: Graph | Plan) -> Graph:
    '''The graph rebound in `sequence` order, no node merged and no edge changed: what a
    drawing puts on its diagonal.'''
    graph = graph_drawn(handed)
    return Graph(OrderedMap((n, graph[n]) for n in sequence(graph)),
                        graph.within)
