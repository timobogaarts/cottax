'''The purposes a recurrence's places outside are named for, with core's `Initial`.'''

from ..core import Mint


class All(Mint):
    '''Every value of a place, one per step, stacked: `^all.x`. Read for a place swept, written for
    one collected; no place is both, one being computed by no node and the other by one.'''


class Final(Mint):
    '''Where a carried state's value after the last step is written: `^final.x`.'''
