'''
The proof that a graph is executable: every entry, at every depth, is answered by one
encloser whose edges lie right against its cycle. A rule group (`Executable`), proved
of a graph and remembered on it.
'''

from collections.abc import Iterator

from .dependencies import Dependencies
from .valid import Valid
from .graph import Graph
from .nesting import Nesting
from .kinds import AbstractConditionalNode, enclosers
from .places import Label, Place
from ..frozen import Violation


def body[G: Graph](g: G) -> G:
    '''
    The graph without its condition nodes: what is run, never answered.
    '''
    drop = set(g.definitions_of(AbstractConditionalNode))
    return g.subgraph(n for n in g.nodes if n not in drop)


# ---------------------------------------------------------------- the rules: what an executable graph obeys

def check_nestings_share_a_cycle(g: Graph) -> Iterator[Violation]:
    '''
    Both ends of every nesting are on one cycle: the inner lies in the outer's cycle. The
    inner's output is required for the outer's inputs and vice-versa -- otherwise the inner
    does not depend on the outer's iterate, or the outer never reads its answer, and it
    could run outside. A pair that is not is inert to the graph, and here it would name an
    encloser answered inside an iteration that never re-runs it.

    p ~ q  in  N \\ A(q)   ∀ (p, q) ∊ W       i.e.  p ∊ S_q, the cycle of q

    Not a rule of `Valid`: nothing that reads a nesting needs it, so a plan may cut a
    nested pair apart and `Unnest` it after.

    Asked first, and of the whole graph: the level rules below read `within`, and a pair
    off its outer's cycle hides its inner from them (it is neither outermost nor a sibling
    of what shares its cycle), so they pass a graph `steps` cannot read.
    '''
    for inner, outer in g.within.items():
        if inner not in Nesting.of(g).cycle_of(outer):
            yield Unreachable(inner, outer)


def check_no_requirements(g: Graph) -> Iterator[Violation]:
    '''
    Every condition node owns something inside: no requirement is left.

    N_P = N_C
    '''
    for n, d in g.definitions_of(AbstractConditionalNode).items():
        if not d.owns_inside:
            yield RequirementUnanswered(n, tuple(d.reads_inside))

def check_body_is_dag(g: Graph) -> Iterator[Violation]:
    '''
    With the condition nodes taken out (`body`) no cycle is left: *functionally acyclic*.

    |S_k| = 1  ∀ S_k ∊ SCC[G \\ N_C],   N_C the condition nodes
    '''
    for cycle in Dependencies.of(body(g)).cycles:
        held = [p for p in enclosers(g.definitions) if set(cycle) <= set(Nesting.of(g).cycle_of(p))]
        if held:
            yield StillCyclic(max(held, key=lambda p: len(Nesting.of(g).enclosing(p))), cycle)
        else:
            yield NoEncloser(cycle)


def check_one_encloser_per_level(g: Graph) -> Iterator[Violation]:
    '''
    No two enclosers nested in the same thing -- both outermost, or both answered
    inside one encloser -- are on one cycle. 

    The mirror of `check_nestings_share_a_cycle`: a nested pair *must* share a
    cycle at the outer's level, siblings *must not*.

    q ≁ q'  in  N \\ A(q)   ∀ q ≠ q' ∊ N_P with A(q) = A(q')

    Same parent (`within`) is the same A(·): in a forest, equal ancestor sets means
    equal chains.
    '''
    ps = set(enclosers(g.definitions))
    for q in enclosers(g.definitions):
        cycle    = Nesting.of(g).cycle_of(q)
        siblings = tuple(p for p in cycle if p in ps and g.within.get(p) == g.within.get(q))
        if len(siblings) > 1 and siblings[0] == q:                  # said once, by the first
            yield SeveralOutermost(cycle, siblings)


def check_all_conditions_on_cycle(g: Graph) -> Iterator[Violation]:
    '''
    Every encloser iterates something, and every condition it holds is produced there:
    on its cycle.

    |S_p| > 1   and   C_p ⊆ ⋃_{k ∊ S_p} O_k   ∀ p ∊ N_P

    A condition nothing on the cycle produces is a constant to the encloser: no
    unknown can move it. A read nothing produces at all (a boundary input) is one.
    '''
    for p in enclosers(g.definitions):
        cycle = Nesting.of(g).cycle_of(p)
        d     = g.definitions[p]
        if len(cycle) == 1:
            yield OutsideCycle(p, tuple(d.owns_inside))
        elif constant := tuple(v for v in d.reads_inside if Dependencies.of(g).owner.get(v) not in cycle):
            yield Constant(p, constant)


def check_other_reads_off_cycle(g: Graph) -> Iterator[Violation]:
    '''
    What an encloser reads outside is not produced on its cycle.

    I^out_p ∩ O(S_p) = ∅   ∀ p ∊ N_P
    '''
    for p in enclosers(g.definitions):
        d    = g.definitions[p]
        held = set(Nesting.of(g).cycle_of(p))
        if inside := tuple(v for v in d.reads_outside if Dependencies.of(g).owner.get(v) in held):
            yield ReadInsideCycle(p, inside)


def check_other_owns_off_cycle(g: Graph) -> Iterator[Violation]:
    '''
    What an encloser owns outside is not read on its cycle.
    O^out_p ∩ I(S_p) = ∅   ∀ p ∊ N_P
    '''
    readers = g.readers
    for p in enclosers(g.definitions):
        d    = g.definitions[p]
        held = set(Nesting.of(g).cycle_of(p))
        if inside := [(v, r) for v in d.owns_outside
                      for r in readers.get(v, ()) if r in held]:
            yield OwnReadInsideCycle(p, tuple(v for v, _ in inside), tuple(r for _, r in inside))


def check_inside_not_read_outside(g: Graph) -> Iterator[Violation]:
    '''
    Where an encloser's inside is not readable outside (`inside_readable_outside`), no node off
    its cycle reads a place inside: what it owns inside, or what a node of its interior owns.

    (O^in_p ∪ O(S_p \\ p)) ∩ I(N \\ S_p) = ∅   ∀ p ∊ N_P with an inside not readable outside
    '''
    readers = g.readers
    for p in enclosers(g.definitions):
        d = g.definitions[p]
        if d.inside_readable_outside:
            continue
        cycle  = Nesting.of(g).cycle_of(p)
        held   = set(cycle)
        inside = (*d.owns_inside, *(v for n in cycle if n != p for v in g.definitions[n].owns))
        if read := [(v, r) for v in inside for r in readers.get(v, ()) if r not in held]:
            yield InsideReadOutside(p, tuple(dict.fromkeys(v for v, _ in read)),
                                    tuple(dict.fromkeys(r for _, r in read)))


class Executable(Valid):
    '''A well-formed graph that can be run: every cycle answered by one encloser, the rest
    functionally acyclic.'''
    rules = (check_nestings_share_a_cycle,
             check_no_requirements, check_one_encloser_per_level, check_body_is_dag,
             check_all_conditions_on_cycle, check_other_reads_off_cycle,
             check_other_owns_off_cycle, check_inside_not_read_outside)


def outline(g: Graph) -> str:
    '''The top level in one line: each component in dependency order, a component
    with an outermost encloser as `encloser[members]`, any other cycle as `[members]`, one
    node bare.'''
    outer = set(Nesting.of(g).outermost)
    def one(component) -> str:
        members = ', '.join(str(n) for n in component)
        if held := [p for p in component if p in outer]:
            return f'{", ".join(str(p) for p in held)}[{members}]'
        return f'[{members}]' if len(component) > 1 else members
    return ' -> '.join(one(c) for c in Dependencies.of(g).components) or '-'


# ----------------------------------------------------------------- violation finals

class Unreachable(Violation):
    inner : Label
    outer : Label
    error    = ValueError
    template = ('{inner!r} and {outer!r} are not on one cycle, so no iteration of the one '
                 're-runs the other and there is nothing for the nesting to mean -- '
                 '`Unnest` it, or keep the pair on one cycle')


class RequirementUnanswered(Violation):
    node       : Label
    conditions : tuple[Place, ...]
    error    = ValueError
    template = ('{node!r} holds {conditions} against nothing: it has no unknowns, so nothing '
                 'can move it -- determine it by a variable on its cycle, or drop it')

class SeveralOutermost(Violation):
    cycle     : tuple[Label, ...]
    enclosers : tuple[Label, ...]
    error    = ValueError
    template = ('cycle {cycle} has several outermost enclosers ({enclosers}) with nothing saying '
                 'which is outer -- one encloser takes one cycle, so merge them into a single '
                 'encloser over every unknown, or `Nest` the others inside one of them. Which is a '
                 'modelling decision, not something the blocking can read off the graph')

class NoEncloser(Violation):
    cycle : tuple[Label, ...]
    error    = ValueError
    template = ('coupled cycle {cycle} has no encloser, so nothing takes it -- `Cut` a '
                 'variable in the cycle and close it from outside, or declare a condition node '
                 'owning something inside the cycle')

class StillCyclic(Violation):
    encloser : Label
    cycle    : tuple[Label, ...]
    error    = ValueError
    template = ('inside {encloser!r}\'s iteration, {cycle} is still cyclic with no encloser on '
                 'it, so nothing takes it. Cut a variable and close it (inside / outside), or nest '
                 'an encloser that takes it in {encloser!r}')

class OutsideCycle(Violation):
    encloser : Label
    unknowns : tuple[Place, ...]
    error    = ValueError
    template = ('{encloser!r} has no body and is in no cycle at its level: nothing it reads '
                 'depends on {unknowns}, so no iteration can determine them -- an encloser\'s '
                 'conditions are computed from its unknowns (e.g. r_u(u) = 0), not given as '
                 'a value')

class Constant(Violation):
    encloser : Label
    places   : tuple[Place, ...]
    error    = ValueError
    template = ('{encloser!r} reads {places} as a condition, but nothing in its cycle produces '
                 'it, so no unknown of the encloser can move it -- a constant is not a condition; '
                 'compute it from the unknowns, or drop it')

class ReadInsideCycle(Violation):
    encloser : Label
    places   : tuple[Place, ...]
    error    = ValueError
    template = ('{encloser!r} reads {places} without holding against it, and it is produced '
                 'inside the block it encloses -- what an encloser reads besides its conditions is '
                 'read before the block runs, '
                 'so it must come from outside (an earlier block, or a boundary input)')

class OwnReadInsideCycle(Violation):
    encloser : Label
    places   : tuple[Place, ...]
    readers  : tuple[Label, ...]
    error    = ValueError
    template = ('{encloser!r} owns {places} without answering it, and it is read by {readers} '
                 'inside the block it encloses -- what it owns besides its unknowns is bound once '
                 'the block is done, so a reader on the cycle would run against a value that does '
                 'not exist yet')

class InsideReadOutside(Violation):
    encloser : Label
    places   : tuple[Place, ...]
    readers  : tuple[Label, ...]
    error    = ValueError
    template = ('{readers} read {places}, which exist only inside {encloser!r}: once it is done '
                'they hold no one value -- read what {encloser!r} owns outside instead, or put '
                'the reader on its cycle')
