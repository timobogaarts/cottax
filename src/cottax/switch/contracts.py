'''Driver family: `Switching`, the arm of a switch its selector names.'''

from ..core.conditional import DriverFamily
from .switch_condition import is_switch


class Switching(DriverFamily):
    '''Answers when its a Switch'''
    accepts = staticmethod(is_switch)
