'''Registers how a DoE is drawn (`NodeDrawing`), its category (`SAMPLE`).'''

from ...core.frozen import answers
from ...consumers.visualization.interface import NodeDrawing
from ...consumers.visualization.interface_types import Drawn, Kind, Slot, Text
from ..doe_condition import DoeCondition


SAMPLE = Kind('sample', 'DoE (run per sample)',
              'what is inside run once per sample, what is collected stacked', False,
              ('#f1cdd8', '#a3456a'))
'''A DoE's one category, in rose.'''

COLLECTED = Text('collect', r'\text{collect}')
SAMPLES   = Text('samples', r'\text{samples}')
'''What labels the collected places' and the tables' slots.'''


@answers(DoeCondition)
class DoeDrawing(NodeDrawing):
    '''`SAMPLE`: the places collected and the tables of samples, a slot each.'''

    def drawn(self, node: DoeCondition) -> Drawn:
        return Drawn(SAMPLE, (Slot((COLLECTED,), node.reads_inside),
                              Slot((SAMPLES,), node.reads_outside)))
