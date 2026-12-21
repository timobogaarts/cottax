'''
What a drawing asks of a node or a place: the answer registered for its class, or, for one
nobody answered, the default: a grey problem with no slots, a place written as its `str`.
'''

from typing import Any

from ...core.frozen import answer
from ...core import ConditionalNode, Graph, Label, Mint, Place
from .interface import InsideDrawing, NodeDrawing, PlaceDrawing
from .interface_types import Drawn, Section


class Undrawn(NodeDrawing):
    '''No category and no slots: a grey problem.'''

    def drawn(self, node: Any) -> Drawn:
        return Drawn(None, ())


class AsStr(PlaceDrawing):
    '''Its `str`, every name its own, in no group.'''

    def spell_plain(self, place: Label) -> str:
        return str(place)

    def spelling(self, place: Label) -> str:
        return str(place)

    def minted_from(self, place: Label) -> tuple[Mint, Place] | None:
        return None

    def namespace_of(self, place: Label, depth: int | None = None) -> tuple[str, ...]:
        return ()


UNDRAWN, AS_STR = Undrawn(), AsStr()


def _subject(node: Any) -> Any:
    '''What answers for a condition node: its condition, where it has one.'''
    return node.condition if isinstance(node, ConditionalNode) else node


def drawn(node: Any) -> Drawn:
    '''How `node` is drawn: a condition node by its condition.'''
    subject = _subject(node)
    return answer(NodeDrawing, subject, UNDRAWN).drawn(subject)


def sections(node: Any, interior: Graph) -> tuple[Section, ...]:
    '''The parts `interior`, what the condition node `node` holds inside, is ringed in: none
    for one ringed whole.'''
    subject = _subject(node)
    found   = answer(InsideDrawing, subject, None)
    return () if found is None else found.sections(subject, interior)


def part_legend(node: Any) -> str:
    '''What a key says of a part of what `node` holds inside, for one with `sections`.'''
    return answer(InsideDrawing, _subject(node), None).legend


def spell_plain(place: Label) -> str:
    return answer(PlaceDrawing, place, AS_STR).spell_plain(place)


def spelling(place: Label) -> str:
    return answer(PlaceDrawing, place, AS_STR).spelling(place)


def minted_from(place: Label) -> tuple[Mint, Place] | None:
    return answer(PlaceDrawing, place, AS_STR).minted_from(place)


def namespace_of(place: Label, depth: int | None = None) -> tuple[str, ...]:
    return answer(PlaceDrawing, place, AS_STR).namespace_of(place, depth)


__all__ = ['drawn', 'part_legend', 'sections', 'spell_plain', 'spelling', 'minted_from', 'namespace_of']
