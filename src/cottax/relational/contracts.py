'''
Driver families: `RootFinding`, `FixedPointIteration`, `Minimisation`,
`ConstrainedMinimisation`, each from a `Start`, each offering `Steps` -- asked for by placing it.
'''

from ..core.conditional import DriverFamily, PerCondition, Side, Start, Steps
from .classification import is_equalities, is_fixed_point, is_optimise, is_unconstrained_optimise


class Scales(PerCondition):
    '''A problem's one `Scaling`, at `^scales.<the problem>`.'''
    side = Side.IN


def is_iteration(node: object) -> bool:
    '''A fixed point with each unknown on the left of exactly one relation: one update
    `u <- g(u)` per unknown.'''
    if not is_fixed_point(node):
        return False
    lhs = [r.lhs for r in node.relations]
    return all(lhs.count(u) == 1 for u in node.unknowns)


class RootFinding(DriverFamily):
    '''Answers equalities, a fixed point among them; from a `Start`, offering `Steps`.'''
    accepts = staticmethod(is_equalities)
    requires, optional = (Start,), (Steps,)


class FixedPointIteration(DriverFamily):
    '''Answers `u = g(u)` by updating each unknown to its `g(u)`; from a `Start`, offering
    `Steps`.'''
    accepts = staticmethod(is_iteration)
    requires, optional = (Start,), (Steps,)


class Minimisation(DriverFamily):
    '''Answers one objective with no relation beside it; from a `Start`, offering `Steps`.'''
    accepts = staticmethod(is_unconstrained_optimise)
    requires, optional = (Start,), (Steps,)


class ConstrainedMinimisation(DriverFamily):
    '''Answers one objective, with or without relations to respect; from a `Start`, scaled
    where given `Scales`, offering `Steps`. Its bounds are relations of the problem over
    parameters, not data of the driver: they change the answer. Scales are the driver's data:
    they do not.'''
    accepts = staticmethod(is_optimise)
    requires, optional = (Start,), (Scales, Steps)
