'''
Driver family: `Integration`, the condition's initial-value problem integrated; asked for each
state's `Trajectory`, which brings the `Times` it is saved at.
'''

from ..core.conditional import DriverFamily, PerCondition, PerUnknown, Side
from .ode_condition import is_ode


class Times(PerCondition):
    '''The times a trajectory is saved at: one array, within the span and monotone in the
    direction of integration; its length is the trajectory's. At `^times.<the problem>` when
    `AssignByRule` names it; a declaration's `times=` names it off the first state.'''
    side = Side.IN


class Trajectory(PerUnknown):
    '''Reported: each state at every one of the `Times`, stacked along a leading axis. At
    `^trajectory.x`, unless `record=` names it.'''
    side, needs = Side.OUT, (Times,)


class Integration(DriverFamily):
    '''Answers an ODE by integrating it: the final state its answer; optionally each state's
    `Trajectory`, one sampling of the solution, the integrator's to give.'''
    accepts = staticmethod(is_ode)
    optional = (Trajectory, Times)
