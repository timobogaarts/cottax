r'''
A recurrence as a condition node: a model run step after step, each step given what the one before
carries on. One carrying nothing is a design of experiments, a model run once per sample.

Dependency:

mints                            (All, Final: what the places outside are named for,
 ||                               beside core's `Initial`)
recurrence_condition             (Swept, Collected, Carried; RecurrenceCondition, the places given
 ||                               and read back per step, each with its place outside;
 ||                               is_recurrence, is_doe)
 ||----------------
 \/               \/
contracts        rewrites        (contracts: Scan and Map, the driver families;
                                  rewrites: AddRecurrence and AddDoE, put around part of a graph)

Imported by name, not here: `contracts`, and what the language tells each consumer
(`consumers/`).

'''

from .mints import All, Final
from .recurrence_condition import Carried, Collected, RecurrenceCondition, Swept, is_doe, is_recurrence
from .rewrites import AddDoE, AddRecurrence

__all__ = ['Swept', 'Collected', 'Carried', 'RecurrenceCondition', 'is_recurrence', 'is_doe',
           'All', 'Final', 'AddDoE', 'AddRecurrence']
