'''Offers `LaxSwitch` and `PythonSwitch`, what runs a `Switching`: traced by jax, or a plain choice.'''

from operator import index
from typing import Any

import jax
import jax.numpy as jnp

from ...core import Place, Violation
from ...core.frozen import choice
from ...consumers.execution.interface import DriverImplementation
from ...consumers.execution.interface_types import Answered, ByRole, Context, Posed
from ..contracts import Switching


def _arm[V: Place](posed: Posed[V], context: Context, number: int) -> Answered:
    '''What arm `number` gives at each place chosen, running only what it needs.'''
    switch  = posed.condition
    arm     = tuple(c.arms[number] for c in switch.chooses)
    outside = dict(zip(switch.arms_outside, posed.fixed(switch.arms_outside, context), strict=True))
    inside  = tuple(dict.fromkeys(p for p in arm if p not in outside))
    handed  = posed.fixed(tuple(h.place for h in switch.hands), context)
    ran     = posed.conditions(handed, context, inside) if inside else ()
    values  = outside | dict(zip(inside, ran, strict=True))
    return tuple(values[p] for p in arm)


def _count(posed: Posed) -> int:
    '''How many arms there are.'''
    return len(posed.condition.chooses[0].arms)


@choice(DriverImplementation)
class LaxSwitch(DriverImplementation):
    '''The arm selected, by `jax.lax.switch`: for any selector, a traced one too. The arms give
    values of one shape and dtype. A selector out of range takes the nearest arm, and one
    differing per sample of a `jax.vmap` runs every arm.'''

    family = Switching

    def __call__[V: Place](self, posed: Posed[V], context: Context,
                           data: ByRole) -> tuple[Answered, ByRole]:
        selector, = posed.fixed((posed.condition.selector,), context)
        selector  = jnp.asarray(selector)
        if selector.dtype == bool:
            selector = selector.astype(int)
        branches = [lambda context, n=n: _arm(posed, context, n) for n in range(_count(posed))]
        return jax.lax.switch(selector, branches, context), {}


@choice(DriverImplementation)
class PythonSwitch(DriverImplementation):
    '''The arm selected, by a plain choice: the others are never called, so the arms may differ
    in shape, or in what jax can trace. For a selector whose value is known: refused where it is
    traced (an input of a jitted function, or inside a solve or a DoE jax traces), and where it
    is out of range.'''

    family = Switching

    def __call__[V: Place](self, posed: Posed[V], context: Context,
                           data: ByRole) -> tuple[Answered, ByRole]:
        place     = posed.condition.selector
        selector, = posed.fixed((place,), context)
        if isinstance(selector, jax.core.Tracer):
            raise SelectorTraced(place).raised
        number = index(selector.item() if hasattr(selector, 'item') else selector)
        if not 0 <= number < _count(posed):
            raise NoSuchArm(place, number, _count(posed)).raised
        return _arm(posed, context, number), {}


# ----------------------------------------------------------------- violation finals

class SelectorTraced(Violation):
    selector : Place
    error    = TypeError
    template = ('the selector {selector!r} is traced by jax here, so its value is not known and '
                '`PythonSwitch` cannot choose by it: use `LaxSwitch`')


class NoSuchArm(Violation):
    selector : Place
    number   : int
    count    : int
    error    = IndexError
    template = 'the selector {selector!r} is {number}, and there are {count} arms, counted from 0'
