'''The algebraic declaring part of a study's surface, `AlgebraicDeclaring`, and the
declarations it builds.'''

from .declarations import (
    EqualityConstraint, FixedPoint, Implicit, InequalityConstraint, Problem, Residual,
)
from .vocabulary import AlgebraicDeclaring

__all__ = [
    'AlgebraicDeclaring',
    'Implicit', 'Residual', 'FixedPoint', 'InequalityConstraint', 'EqualityConstraint', 'Problem',
]
