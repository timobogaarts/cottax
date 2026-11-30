'''
The roles the shipped families give their places, and where each driven problem of a graph
takes one. A role is a class, never a value; its `index` says what its places stand for.
'''

from ..maths import Label, Graph, Place, conditions
from .driver import PerCondition, PerUnknown, Role, Side
from .node import is_driven


class Start(PerUnknown):
    '''Where each unknown starts.'''
    side = Side.IN


class Steps(PerCondition):
    '''Reported: how many iterations the solve took.'''
    side = Side.OUT


def role_slots[N: Label, V: Place](graph: Graph[N, V], role: type[Role]
                                   ) -> tuple[tuple[V, N, V | None], ...]:
    '''Each place a driven problem holds `role` at, in binding order: the place,
    its problem, and what it stands for (`role.index`: an unknown, `None` for the condition
    as a whole). A place two problems take is there twice.'''
    return tuple((place, name, subject)
                 for name in conditions(graph.definitions) if is_driven(node := graph[name])
                 and (by := node.places_for(role)) is not None
                 for subject, place in by.items())
