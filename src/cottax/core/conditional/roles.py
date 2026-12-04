'''
Example two roles (that are used by both ODE/relational)
'''
from .driver import PerCondition, PerUnknown, Side

class Start(PerUnknown):
    '''Where each unknown starts.'''
    side = Side.IN


class Steps(PerCondition):
    '''Reported: how many iterations the solve took.'''
    side = Side.OUT
