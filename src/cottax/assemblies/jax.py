'''
The shipped assembly: pytree places, the algebraic and ode languages, the jax solvers and the
drawings; its surface, its defaults and the joins between consumers.
'''

from collections.abc import Callable, Mapping
from typing import Any

from ..core import (
    Closure, Copy, Initial, Mint,
)
from ..consumers.architectures.cut_rules import (
    ByName, GaussSeidel, GaussSeidelMinimal, GaussSeidelOrdered, Jacobi, NoCuts,
)
from ..core.frozen import OrderedMap, choice
from ..core.conditional import Start, Steps
from ..consumers.architectures import (
    IDF, MDA, MDF, SAND, AtFirstMember, Analysis, Architecture, Bodies, Boxes,
    Architecting, CloseFunctionalCycles, Combine, Coupled, Disciplines, IndividualFeasible, Monolithic,
    MultidisciplinaryFeasible, Resolution, Simultaneous, Solves,
)
from ..consumers.execution import Runnable, Drive, Inputs, Results
from ..consumers.execution.engines.jax import Jittable
from ..consumers.execution.part import Driving, Running
from ..consumers.architectures.interface import Closing
from ..pytree.path import DictKey, GetAttrKey, SequenceKey
from ..pytree.consumers.execution import completed
from ..pytree.consumers.surface import InFull, N, PytreeLocator, Under, V, Var
from ..algebraic import (
    Eq, FixedPointCut, Le, Max, Min, Objective, Relation, AlgebraicCondition, Scaling,
)
from ..algebraic.contracts import (
    ConstrainedMinimisation, FixedPointIteration, Minimisation, RootFinding, Scales,
)
from ..ode import Dt, OdeCondition
from ..ode.contracts import Integration, Times, Trajectory
from ..ode.consumers.declaration import OdeDeclaring, Rate
# The answers the shipped place and language register.
from ..ode import consumers as _ode_answers  # noqa: F401
from ..pytree import consumers as _pytree_answers  # noqa: F401
from ..algebraic import consumers as _algebraic_answers  # noqa: F401
from ..recurrence import consumers as _recurrence_answers  # noqa: F401
from ..switch import consumers as _switch_answers  # noqa: F401
from ..algebraic.consumers.architectures import FixedPointClosing
from ..algebraic.consumers.declaration import (
    EqualityConstraint, FixedPoint, Implicit, InequalityConstraint, Problem, AlgebraicDeclaring,
    Residual,
)
from ..algebraic.consumers.surface import AlgebraicEditing
from ..algebraic.consumers.execution.jax_solvers import (
    BFGS, HostMinimiser, HostProblem, Newton, Picard, ScipyMinimize,
)
from ..algebraic.consumers.execution.jax_solvers.canonical_nlp import (
    Box, NotSquare, box, canonical, scaled, scaled_unknowns, unscaled_unknowns,
)
from ..consumers.declaration import (
    Conventions, Description, Explicit, Shipped, Unimplemented,
)
from ..consumers.declaration.interface import Declaring
from ..consumers.declaration.interface_types import Fact, PlaceWithValue
from ..consumers.surface import Purpose, Surface
from ..consumers.surface import interface_types as _surface_mints
from ..consumers.declaration.interface_types import Solve as _Solve
from ..algebraic import mints as _algebraic_mints
from ..ode import mints as _ode_mints
from ..recurrence import mints as _recurrence_mints
from ..consumers.surface.interface import Editing, Locator, Part
from ..consumers.visualization import (
    DARK, PYXDSM, STYLES, TERRACOTTA, PlainFormat, Style, by_namespace, draw as _draw,
    render as _render, render_html as _render_html, render_matrix_svg as _render_matrix_svg,
    render_xdsm_svg as _render_xdsm_svg, to_dot as _to_dot,
)
from ..consumers.visualization.latex import LatexFormatter


@choice(Part)
class ShippedSurface(AlgebraicDeclaring, OdeDeclaring, AlgebraicEditing, Architecting,
                     Driving, Running):
    '''The surface a study writes through: every shipped part, at the pair's defaults.'''

    @property
    def closing(self) -> Closing:
        '''Each group closed by `copy = var`, the closure at `^closure.<the cycle's first
        member>`.'''
        return FixedPointClosing(AtFirstMember(Closure()))


absolute = ShippedSurface(InFull(), Shipped(by_name=False))
'''No place strings: every place a `V` path or a `VarPath`.'''


def Scope(root: Var, key: type[GetAttrKey] | type[DictKey], by_name: bool = True
          ) -> ShippedSurface:
    '''The shipped surface, a place string one `key` under `root`, and a parameter `reads`
    omits read at its own name unless `by_name` is off.'''
    return absolute.located(Under(root, key)).reading(Shipped(by_name))


flat = Scope(V, DictKey)
'''A plain dict: `flat.function(f, 'y2')` writes `['y2']` and reads each parameter by name.'''


copy, closure, given, start, steps = (
    Purpose(m) for m in (Copy(), Closure(), _surface_mints.Given(), Start(), Steps()))
solve = Purpose(_Solve())
cond, require, lower, upper, target, scales = (
    Purpose(m) for m in (_algebraic_mints.Cond(), _algebraic_mints.Require(),
                         _algebraic_mints.Lower(), _algebraic_mints.Upper(),
                         _algebraic_mints.Target(), Scales()))
rate, initial, span, kinks, jumps, times, trajectory = (
    Purpose(m) for m in (_ode_mints.Rate(), Initial(), _ode_mints.Span(),
                         _ode_mints.Kinks(), _ode_mints.Jumps(), Times(), Trajectory()))
final, every = (Purpose(m) for m in (_recurrence_mints.Final(), _recurrence_mints.All()))
'''Each shipped purpose, called on a name as written for the name derived from it:
`cx.copy('y_2')` is `^copy['y_2']`, `cx.solve('f')` the problem named after `f`,
`cx.given.beside('y', 'k')` a read written as a value.'''


def _drawn(model: Any, kw: Mapping[str, Any]) -> tuple[Any, dict]:
    '''What a drawing draws of `model`, and its arguments with the plain formatter unless one
    is given.'''
    return model, {'formatter': PlainFormat(), **kw}


def render_html(model, **kw):
    '''Visualization's `render_html` of a graph, a proof or a `Plan` (stepped op by op),
    written plainly unless `formatter=` says otherwise (`LatexFormatter(names)`).'''
    model, kw = _drawn(model, kw)
    return _render_html(model, **kw)


def render_xdsm_svg(model, **kw):
    '''Visualization's `render_xdsm_svg`, as `render_html` takes its model and formatter.'''
    model, kw = _drawn(model, kw)
    return _render_xdsm_svg(model, **kw)


def render_matrix_svg(model, **kw):
    '''Visualization's `render_matrix_svg`, as `render_html` takes its model and formatter.'''
    model, kw = _drawn(model, kw)
    return _render_matrix_svg(model, **kw)


def draw(model, **kw):
    '''Visualization's `draw`, as `render_html` takes its model and formatter.'''
    model, kw = _drawn(model, kw)
    return _draw(model, **kw)


def to_dot(model, **kw):
    '''Visualization's `to_dot`, as `render_html` takes its model and formatter.'''
    model, kw = _drawn(model, kw)
    return _to_dot(model, **kw)


def render(model, **kw):
    '''Visualization's `render`, as `render_html` takes its model and formatter.'''
    model, kw = _drawn(model, kw)
    return _render(model, **kw)


__all__ = [
    'V', 'N', 'Description', 'Unimplemented',
    'Explicit', 'Implicit', 'Residual', 'FixedPoint', 'PlaceWithValue', 'InequalityConstraint',
    'EqualityConstraint', 'Problem', 'Fact',
    'Surface', 'Part', 'Declaring', 'Editing', 'AlgebraicDeclaring', 'AlgebraicEditing',
    'Architecting', 'Driving', 'ShippedSurface', 'Drive',
    'Mint', 'Copy', 'Closure', 'Purpose',
    'copy', 'closure', 'given', 'start', 'steps', 'solve', 'cond', 'require', 'lower', 'upper',
    'target', 'scales', 'rate', 'initial', 'span', 'kinks', 'jumps', 'times', 'trajectory',
    'final', 'every',
    'Locator', 'Conventions', 'Shipped', 'PytreeLocator', 'Under', 'InFull',
    'Scope', 'flat', 'absolute',
    'DictKey', 'GetAttrKey', 'SequenceKey',
    'FixedPointClosing', 'FixedPointCut', 'AtFirstMember', 'Combine',
    'GaussSeidel', 'GaussSeidelMinimal', 'GaussSeidelOrdered', 'Jacobi', 'NoCuts', 'ByName',
    'CloseFunctionalCycles', 'Architecture', 'Monolithic', 'Coupled', 'MultidisciplinaryFeasible',
    'IndividualFeasible', 'Simultaneous', 'Analysis', 'MDF', 'IDF', 'SAND', 'MDA', 'Boxes',
    'Bodies', 'Disciplines', 'Solves', 'Resolution',
    'Eq', 'Le', 'Min', 'Max', 'Objective', 'Relation', 'AlgebraicCondition',
    'RootFinding', 'FixedPointIteration', 'Minimisation', 'ConstrainedMinimisation',
    'Scales', 'Scaling', 'scaled', 'scaled_unknowns', 'unscaled_unknowns',
    'OdeDeclaring', 'Rate', 'Dt', 'OdeCondition', 'Integration',
    'Times', 'Trajectory',
    'Newton', 'Picard', 'BFGS', 'ScipyMinimize', 'HostMinimiser', 'HostProblem',
    'canonical', 'box', 'Box', 'NotSquare', 'Jittable',
    'Running', 'Results', 'Inputs', 'Start', 'Runnable', 'completed',
    'PlainFormat', 'LatexFormatter', 'render_xdsm_svg', 'render_matrix_svg', 'by_namespace',
    'render_html', 'draw', 'render', 'to_dot', 'Style', 'STYLES', 'TERRACOTTA', 'PYXDSM', 'DARK',
]


def __getattr__(name: str) -> Any:
    '''`Diffrax`, imported when asked for: it needs the `ode` extra.'''
    if name == 'Diffrax':
        from ..ode.consumers.execution import Diffrax
        return Diffrax
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
