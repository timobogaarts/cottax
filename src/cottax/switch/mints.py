from ..core import Label, Mint


class Arm(Mint):
    '''What the arms of `switch` read in place of a place outside: `^arm(mode).x`.
    Parametrized to allow multiple nodes per switch (a ^arm.x would collide)'''

    switch : Label

    def __str__(self) -> str:
        return f'^arm({self.switch})'
