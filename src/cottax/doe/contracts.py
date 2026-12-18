'''Driver family: `Sampling`, a DoE's inside run once per sample.'''

from ..core.conditional import DriverFamily
from .doe_condition import is_doe


class Sampling(DriverFamily):
    '''Answers a DoE by running its inside once per sample. In what order, or how many at once,
    is the backend's: it changes no value.'''
    accepts = staticmethod(is_doe)
