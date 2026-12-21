'''Registers how a switch is drawn (`NodeDrawing`), its category (`SWITCH`), its arms apart
(`InsideDrawing`), and how what it hands them is written (`MintDrawing`).'''

from ...core import Dependencies, Graph
from ...core.frozen import answers
from ...consumers.visualization.interface import InsideDrawing, MintDrawing, NodeDrawing
from ...consumers.visualization.interface_types import Around, Drawn, Kind, Section, Slot, Text
from ..mints import Arm
from ..switch_condition import SwitchCondition


SWITCH = Kind('switch', 'switch (one arm run)', 'the arm its selector names is run, counted from 0',
              False, ('#d4d5f2', '#4d50a6'))
'''A switch's one category, in indigo.'''

SELECTOR = Text('by', r'\text{by}')
'''What labels the selector's slot.'''


@answers(Arm)
class ArmDrawing(MintDrawing):
    '''What is handed to the arms: written as what it is a copy of, its value being the same.'''

    plain = Around('{}')
    latex = Around('{}')


@answers(SwitchCondition)
class SwitchDrawing(NodeDrawing):
    '''`SWITCH`: each arm's places and the selector, a slot each.'''

    def drawn(self, node: SwitchCondition) -> Drawn:
        arms = tuple(zip(*(c.arms for c in node.chooses), strict=True))
        return Drawn(SWITCH, (*(Slot((Text(str(i), str(i)),), tuple(dict.fromkeys(ps)))
                                for i, ps in enumerate(arms)),
                              Slot((SELECTOR,), (node.selector,))), len(arms))


@answers(SwitchCondition)
class ArmsDrawing(InsideDrawing):
    '''The nodes needed by the same arms are a section, the most shared first: what a node reads
    is needed by every arm the node is.'''

    legend = 'arm of a switch (one is run)'

    def sections(self, node: SwitchCondition, interior: Graph) -> tuple[Section, ...]:
        deps = Dependencies.of(interior)
        ends = [{deps.owner[p] for p in ps if p in deps.owner}
                for ps in zip(*(c.arms for c in node.chooses), strict=True)]
        arms = [set(deps.ancestors(end)) if end else set() for end in ends]
        needed : dict[tuple[int, ...], list] = {}
        for n in interior.nodes:
            needed.setdefault(tuple(i for i, arm in enumerate(arms) if n in arm), []).append(n)
        return tuple(Section(f'arm{"s" if len(by) > 1 else ""} {", ".join(map(str, by))}', tuple(ns), by)
                     for by, ns in sorted(needed.items(), key=lambda kv: (-len(kv[0]), kv[0])))
