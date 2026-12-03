'''`Drive`: every problem not yet implemented gets a backend -- an undriven one the first whose
family accepts it, driven by that family at the places a rule gives; a driven one the first
serving its family.'''

from collections.abc import Callable, Iterator

from ...core import Graph, Composite, GraphOp, Violation
from ...core.frozen import OrderedMap
from ...core.conditional.assign import assigned_by_rule
from ...core import ConditionalNode, drivers_in
from ...core.conditional import DriverFamily, Role
from ...core.realisation import Implement, is_implemented
from .interface import DriverImplementation
from .refusals import NoneAccepts, NoneImplements, NotOptionalAnywhere
from .run import serves


def check_each_served(op: 'Drive', graph: Graph) -> Iterator[Violation]:
    '''Each problem not yet implemented has a backend among `implementations`: one whose
    family accepts it, or, driven already, one serving its family.'''
    for p, node in op.pending(graph).items():
        if op.backend(node) is None:
            yield (NoneImplements(p, node.driver.family.__name__) if node.driver is not None
                   else NoneAccepts(p, node))


def check_optional_listed_somewhere(op: 'Drive', graph: Graph) -> Iterator[Violation]:
    '''Each role asked is optional in the family of some problem it drives: one no problem
    lists would be asked for and placed nowhere.'''
    if wired := op.wired(graph):
        listed = {r for family in wired.values() for r in family.optional}
        if extra := tuple(r.__name__ for r in op.optional_chosen if r not in listed):
            yield NotOptionalAnywhere(repr(op), extra)


def check_implementations_serve(op: 'Drive', graph: Graph) -> Iterator[Violation]:
    '''Each backend picked supports the optional roles its problem's driver uses -- the one placed here, or
    the one already on the problem -- asked before the graph is touched.'''
    wired = op.wired(graph)
    for p, implementation in op.picked(graph).items():
        family = wired[p] if p in wired else graph[p].driver.family
        optional_chosen = op.optional_chosen_for(family) if p in wired else graph[p].driver.optional_chosen
        yield from serves(p, implementation, family, optional_chosen)


class Drive(Composite):
    '''Every problem not yet implemented, implemented by the first of `implementations`
    serving it: an undriven one by the first whose family accepts it, and driven by that
    family at the places the rule `places` gives each role (as `AssignByRule` takes it), each
    role of `optional_chosen` wired where the family lists it optional; a driven one by the first serving its
    family. The order of `implementations` is a priority: it decides, say, whether an
    undriven fixed point is iterated or root-found. One already implemented is left alone.'''

    implementations : tuple[DriverImplementation, ...]
    places          : Callable[..., tuple]
    optional_chosen     : tuple[type[Role], ...] = ()
    '''The optional roles wired on each problem whose family lists them optional; one no
    problem lists is refused.'''

    checks_graph = (check_each_served, check_optional_listed_somewhere, check_implementations_serve)

    def pending(self, graph: Graph) -> OrderedMap:
        '''Every condition node not yet implemented.'''
        return OrderedMap((p, node) for p, node in graph.definitions_of(ConditionalNode).items()
                          if not is_implemented(node))

    def backend(self, node: ConditionalNode) -> DriverImplementation | None:
        '''The first backend serving `node`: of its family if driven, else accepting it.'''
        fits = ((lambda i: i.family is node.driver.family) if node.driver is not None
                else (lambda i: i.family.accepts(node.condition)))
        return next((i for i in self.implementations if fits(i)), None)

    def picked(self, graph: Graph) -> OrderedMap:
        '''Per problem not yet implemented, its backend; one with none is `check_each_served`'s.'''
        return OrderedMap((p, i) for p, node in self.pending(graph).items()
                          if (i := self.backend(node)) is not None)

    def wired(self, graph: Graph) -> OrderedMap:
        '''Per problem it drives, the family it is placed under.'''
        driven = drivers_in(graph)
        return OrderedMap((p, i.family) for p, i in self.picked(graph).items() if p not in driven)

    def optional_chosen_for(self, family: type[DriverFamily]) -> tuple[type[Role], ...]:
        '''What of `optional_chosen` that family lists as optional.'''
        return tuple(r for r in self.optional_chosen if r in family.optional)

    def _ops(self, graph: Graph) -> tuple[GraphOp, ...]:
        picked = self.picked(graph)
        return (*(assigned_by_rule(graph, p, family, self.places, self.optional_chosen_for(family))
                  for p, family in self.wired(graph).items()),
                *((Implement(picked),) if picked else ()))


__all__ = ['Drive']
