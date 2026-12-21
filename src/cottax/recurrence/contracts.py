'''Driver families: `Scan`, the inside run step after step; `Map`, a DoE's, whose steps are
independent.'''

from ..core.conditional import DriverFamily
from .recurrence_condition import is_doe, is_recurrence


class Scan(DriverFamily):
    '''Answers a recurrence, a DoE among them, by running its inside in order, each step given what
    the one before carries on.'''
    accepts = staticmethod(is_recurrence)


class Map(DriverFamily):
    '''Answers a DoE by running its inside once per sample. In what order, or how many at once,
    is the backend's: it changes no value.'''
    accepts = staticmethod(is_doe)
