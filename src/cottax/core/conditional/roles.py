'''
The roles the shipped families give their places, and where each driven problem of a graph
takes one. A role is a class, never a value; its `index` says what its places stand for.
'''

from ..maths import Label, Graph, Place
from .driver import ConditionItselfType, PerCondition, PerUnknown, Role, Side
from .node import ConditionalNode


class Start(PerUnknown):
    '''Where each unknown starts.'''
    side = Side.IN


class Steps(PerCondition):
    '''Reported: how many iterations the solve took.'''
    side = Side.OUT


def role_slots[N: Label, V: Place](graph: Graph[N, V], role: type[Role]
                                   ) -> tuple[tuple[V, N, V | ConditionItselfType], ...]:
    '''Each place a driven problem holds `role` at, in binding order: the place,
    its problem, and what it stands for (`role.index`: an unknown, `ConditionItself` for the condition
    as a whole). A place two problems take is there twice.'''
    return tuple((place, name, subject)
                 for name, node in graph.definitions_of(ConditionalNode).items()
                 if node.driver is not None and role in node.driver.places
                 for subject, place in node.places_for(role).items())
