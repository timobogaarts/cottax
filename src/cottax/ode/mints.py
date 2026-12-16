'''The purposes the ODE's declarations derive names for; its roles (`Times`, `Trajectory`,
`contracts.py`) are purposes of their own.'''

from ..core import Mint


class Rate(Mint):
    '''What a rate's function writes per state, the state's rate: `^rate.x`.'''


class Initial(Mint):
    '''Where a state's initial value is read unless `initial=` names it: `^initial.x`.'''


class Span(Mint):
    '''Where the span is read unless `span=` names it: `^span.<the first state>`.'''


class Kinks(Mint):
    '''Where the times the rate bends at are read, written as a value: `^kinks.<the first
    state>`.'''


class Jumps(Mint):
    '''Where the times the rate jumps at are read, written as a value: `^jumps.<the first
    state>`.'''

