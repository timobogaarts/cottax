'''
What drawing asks. Of a node class: how a condition node is drawn (`NodeDrawing`) [answer], and
the parts its inside falls into (`InsideDrawing`) [answer].
Of a place class: how a place is written (`PlaceDrawing`) [answer]. Of a purpose: how a name
derived for it is written (`MintDrawing`) [answer]. Of a study: how a name is written
(`Formatter`) [choice].
'''

from abc import abstractmethod
from typing import Any

from ...core.frozen import AbstractVar, Answer, Choice
from ...core import AbstractConditionalNode, Condition, Graph, Label, Mint, Place
from .interface_types import Drawn, Notation, Section, Text


# ============================================================================ registered

class NodeDrawing(Answer):
    '''How a condition node is drawn.'''

    about = (Condition, AbstractConditionalNode)
    '''A condition node is answered by its condition's class; a node kind with no
    condition by its own.'''

    @abstractmethod
    def drawn(self, node: Any) -> Drawn:
        '''Its category and slots.'''


class InsideDrawing(Answer):
    '''The parts what a condition node holds inside falls into, each ringed apart. One nobody
    answers for is ringed whole.'''

    about = (Condition, AbstractConditionalNode)

    legend : AbstractVar[str]
    '''What a key says of one part, whichever it is.'''

    @abstractmethod
    def sections(self, node: Any, interior: Graph) -> tuple[Section, ...]:
        '''The parts of `interior`: every node in one, a part reading only those before it.'''


class PlaceDrawing(Answer):
    '''How a place is written in a drawing, and a node name of its kind.'''

    about = (Place, Label)

    @abstractmethod
    def spell_plain(self, place: Label) -> str:
        '''A name written plainly: a key within one picture, its identity there whatever it
        shows. A picture refuses two places, or two node names, sharing one
        (`refusals.SpelledAlike`).'''

    @abstractmethod
    def spelling(self, place: Label) -> str:
        '''A name as its own kind writes it in full, in a one-line summary or a refusal.'''

    @abstractmethod
    def minted_from(self, place: Label) -> tuple[Mint, Place] | None:
        '''`(purpose, what it stands for)` for a minted name, else `None`.'''

    @abstractmethod
    def namespace_of(self, place: Label, depth: int | None = None) -> tuple[str, ...]:
        '''The group a name declares: the names it sits under, at most `depth` of them.'''


class MintDrawing(Answer):
    '''How a name derived for a purpose is written over what it stands for: `plain` in plain
    text, `latex` in LaTeX. A purpose nobody answers for is written by its spelling,
    `copy(·)`.'''

    about = Mint

    plain : AbstractVar[Notation]
    latex : AbstractVar[Notation]


# ============================================================================ chosen

class Formatter(Choice):
    '''
    How a drawing writes a name. `spell(path)` is the name of a place in the formatter's
    own source, `set(source)` that source as what a drawing sets (`MARKUP` runs),
    `label(text)` a text naming no place written in its own source (a boundary box), and
    `text(text)` one written in each (a slot's, `Text`), set from its own. A minted name
    is written by `shown`: `outright(path)` says the formatter names it itself, and
    otherwise `notation(m)` is how its purpose is written over what it stands for: its
    `MintDrawing`, unless the formatter overrides it. Named by a drawing's `formatter=`.

    Handed in as:

    render_xdsm_svg(graph, formatter=PlainFormat(notation={Copy: Around('{}′')})) where the
    argument is a Formatter: names as words, a cut's copy primed.
    '''

    @abstractmethod
    def spell(self, path: Place) -> str:
        ...

    @abstractmethod
    def set(self, source: str) -> str:
        ...

    @abstractmethod
    def label(self, text: str) -> str:
        ...

    @abstractmethod
    def text(self, text: Text) -> str:
        ...

    @abstractmethod
    def outright(self, path: Place) -> bool:
        ...

    @abstractmethod
    def notation(self, m: Mint) -> Notation:
        ...


__all__ = ['NodeDrawing', 'InsideDrawing', 'PlaceDrawing', 'MintDrawing', 'Formatter']
