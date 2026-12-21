'''`AddSwitch`: a switch choosing between places a graph computes, the nodes only they need inside it.'''

from collections.abc import Iterator

from ..core import (
    Composite, ConditionalNode, Dependencies, FunctionalNode, Graph, GraphOp, Insert, Label, Nest,
    Place, Replace, Unnest, Valid, Violation, enclosers,
)
from ..core.frozen import OrderedMap, as_ordered_map, converted
from ..core.plan.places import Derived, Fresh
from .mints import Arm
from .switch_condition import Chosen, Handed, SwitchCondition


def check_name_is_free(op: 'AddSwitch', graph: Graph) -> Iterator[Violation]:
    '''No node has the switch's name: what is inside is read off the graph with it added.'''
    if op.at in graph:
        yield SwitchNameTaken(op.at)


def check_chosen_are_free(op: 'AddSwitch', graph: Graph) -> Iterator[Violation]:
    '''No node computes a place chosen: what is inside is read off who reads it from the switch.'''
    if owned := tuple(p for p in op.choose if p in graph.owners):
        yield ChoosesComputed(owned)


class AddSwitch[N: Label, V: Place](Composite[N, V]):
    '''
    Each place of `choose` computed by the arm `selector` names, only that arm run.

    The nodes only the arms need go inside, reading `^arm(at).x` where they read `x`; the rest
    (one read elsewhere too, one depending on nothing) stays outside and runs whatever is
    selected. A solve inside is nested in the switch, and the switch in a solve it is in the
    loop of, with any other switch or DoE that loop runs through.

    Args:
        at: the node name the switch is bound at.
        selector: the place read for which arm, counted from 0.
        choose: per place chosen its arms, in the selector's order: a place computed, or one
            from outside.
    '''

    at       : N
    selector : V
    choose   : OrderedMap[V, tuple[V, ...]] = converted(as_ordered_map)

    needs        = Valid
    checks_graph = (check_name_is_free, check_chosen_are_free)

    def _ops(self, graph: Graph[N, V]) -> tuple[GraphOp[N, V], ...]:
        arms   = tuple(dict.fromkeys(p for ps in self.choose.values() for p in ps))
        opened, around, beside = self._opened(graph, arms)
        inside = self._inside(graph, opened)
        if not inside:
            raise NothingInside(self.at, arms).raised

        arm    = Arm(self.at)
        owned  = {v for n in inside for v in graph[n].owns}
        copies = {p: arm(p) for p in dict.fromkeys(v for n in inside for v in graph[n].reads)
                  if p not in owned}
        node   = ConditionalNode(SwitchCondition(
            self.selector, tuple(Handed(p, c) for p, c in copies.items()),
            tuple(Chosen(p, ps) for p, ps in self.choose.items()),
            tuple(p for p in arms if p not in owned)))
        known  = {*graph.variables, *graph.places}
        made   = ({p: Fresh() for p in (self.selector, *arms, *self.choose) if p not in known}
                  | {c: Derived(p, arm) for p, c in copies.items()})

        outermost = tuple(p for p in enclosers(graph.definitions)
                          if p in inside and graph.within.get(p) not in inside)
        return (Insert({self.at: node}, made=made),
                Replace({n: graph[n].relabel(copies) for n in inside}),
                *(Unnest(p) for p in outermost if p in graph.within),
                *(Nest(p, self.at) for p in outermost),
                *(Nest(self.at, p) for p in around[-1:]),
                *(Nest(p, o) for p, o in beside.items() if p not in inside and p not in graph.within))

    def _opened(self, graph: Graph[N, V], arms: tuple[V, ...]
                ) -> tuple[Graph[N, V], tuple[N, ...], dict[N, N]]:
        '''The graph with the switch a plain node reading its arms, less every solve it is in the
        loop of (which opens the loop); those solves, outermost first; and each encloser the
        loop of one runs through, to the innermost such one. Refused where which solve is around
        is not said, or no solve is.'''
        opened = Graph({**graph.definitions,
                        self.at: FunctionalNode((self.selector, *arms), tuple(self.choose))})
        around, beside = [], {}
        while len(loop := next(c for c in Dependencies.of(opened).components if self.at in c)) > 1:
            held  = tuple(p for p in enclosers(opened.definitions) if p in loop and self._around(opened, p))
            outer = tuple(p for p in held if graph.within.get(p) not in held)
            if len(outer) != 1:
                raise (SeveralAround(self.at, outer) if outer else LoopOpen(self.at, loop)).raised
            around += outer
            beside |= {p: outer[0] for p in enclosers(opened.definitions) if p in loop and p not in held}
            opened  = opened.subgraph(n for n in opened.nodes if n not in outer)
        return opened, tuple(around), beside

    def _around(self, opened: Graph[N, V], p: N) -> bool:
        '''Whether the switch is inside `p`: it depends on what `p` gives inside, and what `p`
        reads inside on it, by a way not through `p`. A switch or a DoE the loop only runs
        through, in by what it reads outside, is not around.'''
        rest = opened.subgraph(n for n in opened.nodes if n != p)
        deps = Dependencies.of(rest)
        after, known = set(deps.descendants((self.at,))), set(rest.variables)
        return (self.at in deps.reach(v for v in opened[p].owns_inside if v in known)
                and any(deps.owner.get(v) in after for v in opened[p].reads_inside))

    def _inside(self, graph: Graph[N, V], opened: Graph[N, V]) -> tuple[N, ...]:
        '''The nodes the switch needs that nothing else does and that depend on something handed
        to them: the most of them, so dropped until each left is both.'''
        inside = set(Dependencies.of(opened).ancestors((self.at,))) - {self.at}
        while True:
            needed = {n for n in inside if self.selector not in graph[n].owns and all(
                r in inside for v in graph[n].owns for r in graph.readers.get(v, ()))}
            owned  = {v for n in needed for v in graph[n].owns}
            fed    = {n for n in needed if any(v not in owned for v in graph[n].reads)}
            part   = graph.subgraph(n for n in graph.nodes if n in needed)
            kept   = set(Dependencies.of(part).descendants(fed)) if fed else set()
            if kept == inside:
                return tuple(n for n in graph.nodes if n in inside)
            inside = kept

    def __repr__(self) -> str:
        chosen = ', '.join(f'{p} from {" | ".join(map(str, ps))}' for p, ps in self.choose.items())
        return f'switch({self.at}: {chosen} by {self.selector})'


# ----------------------------------------------------------------- violation finals

class SwitchNameTaken(Violation):
    node : Label
    error    = ValueError
    template = '{node!r} is already a node of the graph: give the switch a name of its own'


class ChoosesComputed(Violation):
    places : tuple[Place, ...]
    error    = ValueError
    template = ('{places!r} are already computed: the switch computes what it chooses, so have '
                'each arm compute a place of its own (`Rename` the node computing it now)')


class NothingInside(Violation):
    node : Label
    arms : tuple[Place, ...]
    error    = ValueError
    template = ('no node is needed by the arms {arms!r} of {node!r} alone, so every one runs '
                'whatever is selected: choose between them in a function instead')


class SeveralAround(Violation):
    node   : Label
    solves : tuple[Label, ...]
    error    = ValueError
    template = ('{node!r} is in a loop with {solves!r}, and nothing says which is around it and '
                'which in an arm or beside it: `Nest` the others in the one around it first')


class LoopOpen(Violation):
    node : Label
    loop : tuple[Label, ...]
    error    = ValueError
    template = ('{node!r} closes the loop {loop!r}, which no solve takes: `Cut` a place on it and '
                'close it by a solve first')
