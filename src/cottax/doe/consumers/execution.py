'''Offers `Vmap` and `LaxMap`, what runs a `Sampling` in jax: all samples at once, or in turn.'''

from collections.abc import Callable
from typing import Any

import jax

from ...core import Place
from ...core.frozen import choice
from ...consumers.execution.interface import DriverImplementation
from ...consumers.execution.interface_types import Answered, ByRole, Context, Posed
from ..contracts import Sampling


def _posed[V: Place](posed: Posed[V], context: Context
                     ) -> tuple[Callable[[tuple[Any, ...]], tuple[Any, ...]], tuple[Any, ...]]:
    '''What is collected as a function of one sample, and the tables. Only what is collected
    leaves the function: the map answers at the tables too, which a batch would copy per sample.'''
    tables = posed.fixed(posed.condition.reads_outside, context)
    count  = len(posed.condition.reads_inside)
    return lambda sample: posed.conditions(sample, context)[:count], tables


@choice(DriverImplementation)
class Vmap(DriverImplementation):
    '''Every sample at once, by `jax.vmap`. A `lax.cond` on a sampled value runs both sides.'''

    family = Sampling

    def __call__[V: Place](self, posed: Posed[V], context: Context,
                           data: ByRole) -> tuple[Answered, ByRole]:
        one, tables = _posed(posed, context)
        return jax.vmap(one)(tables), {}


@choice(DriverImplementation)
class LaxMap(DriverImplementation):
    '''One sample after another, by `jax.lax.map`: slower than `Vmap`, in the memory of one
    sample, and a `lax.cond` runs only the side taken.'''

    family = Sampling

    def __call__[V: Place](self, posed: Posed[V], context: Context,
                           data: ByRole) -> tuple[Answered, ByRole]:
        one, tables = _posed(posed, context)
        return jax.lax.map(one, tables), {}
