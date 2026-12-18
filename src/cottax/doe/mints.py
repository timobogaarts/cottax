'''The purposes a DoE's tables are named for.'''

from ..core import Mint


class Samples(Mint):
    '''Where a swept place's samples are read: `^samples.x`.'''


class Sampled(Mint):
    '''Where a collected place's values are written, one per sample: `^sampled.y`.'''
