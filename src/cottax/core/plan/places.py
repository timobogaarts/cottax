'''
Edits change the places in the graph and may derive locations from them or merge two places. 
This file defines the interface how such facts are carried through the Edit. 

Examples include keeping Units if a variable gets copied (Copy) but not starting values.

Usage:
    @answers((Unit, Rate))            # kind first, then purpose (mint)
    class _(Derivation): ...          # what the new place carries, from its source's

    @answers(Unit)
    class _(Wiring): ...              # what the target keeps, both carrying one or refuses

Core answers nothing: each kind says what it keeps, a copy included (`(Unit, Copy)`), so a
kind that says nothing is lost visibly, never carried silently (a `Value` on a cut's copy
would become its start). 

Nothing answered for a derivation: not carried.
For a wiring, see `Wiring`.
'''

from abc import abstractmethod
from collections.abc import Iterator, Mapping

from ..frozen import Answer, Frozen, OrderedMap, Pair, Violation, answer_for_class, answer_for_pair
from ..maths.definition import Attributes
from ..maths.graph import Graph
from ..maths.mints import Mint
from ..maths.places import Label, Place


# ---------------------------------------------------------------- what kinds answer

class Derivation(Answer):
    '''What a place made for a purpose carries of a kind its source carries: answered per
    (kind, purpose), the kind's ancestry asked first. None found: not carried.'''
    about = Pair(object, Mint)

    @abstractmethod
    def derived(self, value: object, mint: Mint) -> object:
        '''The new place's value, from its source's.'''


class Wiring(Answer):
    '''
    What a place keeps of a kind when another carrying one too is wired onto it: answered
    per kind. Wiring `x` onto an existing `y` (a `Rename` onto it), per kind:

        y (target)   x (incoming)   y afterwards
        Unit: m      nothing        Unit: m       y keeps its own
        Unit: m      Unit: m        Unit: m       they agree
        Unit: m      Unit: km       refused (`WiredDiffer`), unless `Unit` answers `Wiring`
        nothing      Unit: km       nothing       never added, whatever is answered

    The answer is asked only where both carry the kind.
    '''
    about = object

    @abstractmethod
    def wired(self, target: object, incoming: object) -> object:
        '''What the target keeps, both carrying one.'''


# ---------------------------------------------------------------- how an op says a place came about

class Derived[V: Place](Frozen):
    '''A place made from `source`, for the purpose `mint`.'''
    source : V
    mint   : Mint

    def entry[N: Label](self, graph: Graph[N, V], place: V) -> Attributes:
        '''Per kind the source carries, what that kind answers for the purpose; a kind
        answering nothing is not carried.'''
        return OrderedMap((k, d.derived(v, self.mint))
                          for k, v in graph.places.get(self.source, OrderedMap()).items()
                          if (d := answer_for_pair(Derivation, k, type(self.mint), None)) is not None)

    def conflicts[N: Label](self, graph: Graph[N, V], place: V) -> Iterator[Violation]:
        '''None: a derivation is asked of one source.'''
        return iter(())


class Wired[V: Place](Frozen):
    '''A place that exists, now also read where `source` was.'''
    source : V

    def entry[N: Label](self, graph: Graph[N, V], place: V) -> Attributes:
        '''The target's own, each kind the source carries too reconciled by its `Wiring`.
        Nothing is added the target lacks. Assumes `conflicts` found none.'''
        target   = graph.places.get(place, OrderedMap())
        incoming = graph.places.get(self.source, OrderedMap())
        return OrderedMap((k, w.wired(v, incoming[k])
                              if k in incoming and (w := answer_for_class(Wiring, k, None)) is not None
                              else v)
                          for k, v in target.items())

    def conflicts[N: Label](self, graph: Graph[N, V], place: V) -> Iterator[Violation]:
        '''A kind both carry, with different values and no `Wiring` to say which holds.'''
        target   = graph.places.get(place, OrderedMap())
        incoming = graph.places.get(self.source, OrderedMap())
        for k, v in target.items():
            if k in incoming and incoming[k] != v and answer_for_class(Wiring, k, None) is None:
                yield WiredDiffer(self.source, place, k.__name__)


class Moved[V: Place](Frozen):
    '''A place that is `source` under a new name, `source` no longer named: it carries the
    whole entry, no kind asked. One answer only, so nothing to register.'''
    source : V

    def entry[N: Label](self, graph: Graph[N, V], place: V) -> Attributes:
        '''The source's entry, as it is.'''
        return graph.places.get(self.source, OrderedMap())

    def conflicts[N: Label](self, graph: Graph[N, V], place: V) -> Iterator[Violation]:
        '''None: the place is new, so nothing to reconcile.'''
        return iter(())


class Fresh(Frozen):
    '''A place made from nothing: it carries nothing.'''

    def entry[N: Label, V: Place](self, graph: Graph[N, V], place: V) -> Attributes:
        '''Empty.'''
        return OrderedMap()

    def conflicts[N: Label, V: Place](self, graph: Graph[N, V], place: V) -> Iterator[Violation]:
        '''None: nothing comes from anywhere.'''
        return iter(())


type Relation[V: Place] = Derived[V] | Wired[V] | Moved[V] | Fresh


# ---------------------------------------------------------------- an op's check and body

def unresolved[N: Label, V: Place](graph: Graph[N, V], relations: Mapping[V, Relation[V]]) -> Iterator[Violation]:
    '''Where `relations` cannot be resolved on `graph`: what an op's `checks_graph` yields.'''
    for place, relation in relations.items():
        yield from relation.conflicts(graph, place)


def resolved[N: Label, V: Place](graph: Graph[N, V], relations: Mapping[V, Relation[V]]
                       ) -> OrderedMap[V, Attributes]:
    '''Per place in `relations`, its whole entry once its relation holds (possibly empty):
    an `Edit`'s `set_places`. Assumes `unresolved` found nothing.'''
    return OrderedMap((place, relation.entry(graph, place)) for place, relation in relations.items())


# ----------------------------------------------------------------- violation finals

class WiredDiffer(Violation):
    source : Place
    target : Place
    kind   : str
    error    = ValueError
    template = ('{source!r} is wired onto {target!r}, and they carry different {kind}: '
                'answer `Wiring` for {kind} to say which holds')


__all__ = ['Derived', 'Wired', 'Relation', 'Derivation', 'Wiring', 'resolved', 'unresolved',
           'WiredDiffer']
