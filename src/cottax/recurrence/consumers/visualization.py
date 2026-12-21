'''Registers how a recurrence is drawn (`NodeDrawing`), its category `RECUR`, or `SAMPLE` for a DoE.'''

from ...core.frozen import answers
from ...consumers.visualization.interface import NodeDrawing
from ...consumers.visualization.interface_types import Drawn, Kind, Slot, Text
from ..recurrence_condition import RecurrenceCondition, is_doe


SAMPLE = Kind('sample', 'DoE (run per sample)',
              'what is inside run once per sample, what is collected stacked', False,
              ('#f1cdd8', '#a3456a'))
'''A DoE's one category, in rose.'''

RECUR = Kind('recur', 'recurrence (run per step)',
             'what is inside run step after step, what a step carries given to the next', False,
             ('#f3d3bd', '#a85a24'))
'''The category of one that carries something, in orange.'''

COLLECTED = Text('collect', r'\text{collect}')
OVER      = Text('over', r'\text{over}')
NEXT      = Text('next', r'\text{next}')
INITIAL   = Text('initial', r'\text{initial}')
'''What labels the slots: of the places collected, the tables, what is carried on, and the initial
values.'''


@answers(RecurrenceCondition)
class RecurrenceDrawing(NodeDrawing):
    '''`SAMPLE` or `RECUR`: what is carried on, the places collected, the initial values and the
    tables, a slot each where there are any.'''

    def drawn(self, node: RecurrenceCondition) -> Drawn:
        slots = ((NEXT, tuple(c.next for c in node.carries)),
                 (COLLECTED, tuple(c.place for c in node.collects)),
                 (INITIAL, tuple(c.initial for c in node.carries)),
                 (OVER, tuple(s.table for s in node.sweeps)))
        return Drawn(SAMPLE if is_doe(node) else RECUR,
                     tuple(Slot((label,), places) for label, places in slots if places))
