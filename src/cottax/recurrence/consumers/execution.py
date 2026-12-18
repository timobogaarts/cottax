'''Offers `Vmap` and `LaxMap`, what runs a `Map` in jax: all samples at once, or in turn; and
`LaxScan`, what runs a `Scan`.'''

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp

from ...core import Place
from ...core.frozen import choice
from ...consumers.execution.interface import DriverImplementation
from ...consumers.execution.interface_types import Answered, ByRole, Context, Posed
from ..contracts import Map, Scan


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

    family = Map

    def __call__[V: Place](self, posed: Posed[V], context: Context,
                           data: ByRole) -> tuple[Answered, ByRole]:
        one, tables = _posed(posed, context)
        return jax.vmap(one)(tables), {}


@choice(DriverImplementation)
class LaxMap(DriverImplementation):
    '''One sample after another, by `jax.lax.map`: slower than `Vmap`, in the memory of one
    sample, and a `lax.cond` runs only the side taken.'''

    family = Map

    def __call__[V: Place](self, posed: Posed[V], context: Context,
                           data: ByRole) -> tuple[Answered, ByRole]:
        one, tables = _posed(posed, context)
        return jax.lax.map(one, tables), {}


@choice(DriverImplementation)
class LaxScan(DriverImplementation):
    '''One step after another, by `jax.lax.scan`. What is carried keeps its shape and dtype from
    step to step, the initial value's. It runs a DoE too, as `LaxMap` does.'''

    family = Scan

    def __call__[V: Place](self, posed: Posed[V], context: Context,
                           data: ByRole) -> tuple[Answered, ByRole]:
        recurrence = posed.condition
        initial    = posed.fixed(tuple(c.initial for c in recurrence.carries), context)
        tables     = posed.fixed(tuple(s.table for s in recurrence.sweeps), context)
        count      = len(recurrence.carries)

        def step(states: tuple[Any, ...], rows: tuple[Any, ...]) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
            values = posed.conditions((*states, *rows), context, recurrence.reads_inside)
            return values[:count], values[count:]

        final, collected = jax.lax.scan(step, jax.tree.map(jnp.asarray, initial), tables,
                                        length=recurrence.steps)
        return (*final, *collected), {}
