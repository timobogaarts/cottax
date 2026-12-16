'''
`core/plan/places.py` and the `Edit` fields it fills: what a place an op makes carries, by
what is answered per kind of attribute (`Derivation`, `Wiring`), and the Edit's account of
every place it makes (`set_places`, `fresh`, `FactsUnaccounted`).
'''

import pytest

from cottax.core import Copy, Graph, Mint, Minting, NodeDefinition
from cottax.core.frozen import OrderedMap, answer_for_pair, answers
from cottax.core.plan import Derivation, Derived, Edit, Wired, Wiring, resolved, unresolved
from cottax.core.plan import edit as edit_module
from cottax.core.plan.edit import FactsUnaccounted, SetAndFresh
from cottax.core.plan.places import WiredDiffer
from toy_places import Segmented


class W(Segmented):
    '''A place as a word; a purpose worn as its first segment.'''
    def __init__(self, word):
        self.segments = (tuple(word.split('.')) if word else ()) if isinstance(word, str) else tuple(word)
    def __eq__(self, other):          return type(other) is W and other.segments == self.segments
    def __hash__(self):               return hash(self.segments)
    def __repr__(self):               return '.'.join(map(str, self.segments))


@answers(W)
class WMinting(Minting):
    def minted(self, m, w):   return W((m, *w.segments))
    def mint_of(self, w):     return next((k for k in w.segments[:1] if isinstance(k, Mint)), None)
    def unminted(self, w):    return W(w.segments[1:]) if self.mint_of(w) else w


class Node(NodeDefinition):
    reads : tuple = ()
    owns  : tuple = ()
    def relabel(self, renaming):
        return Node(tuple(renaming.get(v, v) for v in self.reads),
                    tuple(renaming.get(v, v) for v in self.owns))


def node(reads, owns): return Node(tuple(map(W, reads)), tuple(map(W, owns)))


# ---------------------------------------------------------------- the tests' kinds and purposes

class Unit:      '''Registered for `Twin`, and wired by keeping the target's.'''
class Note:      '''Registered for nothing.'''
class Scale:     '''A kind whose ancestry is asked first.'''
class Narrow(Scale): ...
class Twin(Mint):    '''A purpose of the tests' own.'''
class Guess(Mint):   ...
class Sharp(Guess):  ...


@answers((Unit, Twin))
class UnitTwinned(Derivation):
    def derived(self, value, mint): return f'{value}/twin'

@answers(Unit)
class UnitKept(Wiring):
    def wired(self, target, incoming): return target

@answers((Unit, Copy))
class UnitCopied(Derivation):
    def derived(self, value, mint): return value

@answers((Scale, Mint))
class ScaleAny(Derivation):
    def derived(self, value, mint): return ('scale', value)

@answers((object, Guess))
class GuessAny(Derivation):
    def derived(self, value, mint): return ('guess', value)


x, y, c = W('x'), W('y'), W('c')


def carrying(**entries):
    return Graph({W('a'): node(['x'], ['y'])}, places={W(p): e for p, e in entries.items()})


# ---------------------------------------------------------------- deriving

def test_a_derived_place_carries_what_is_registered_and_nothing_else():
    g = carrying(x={Unit: 'm', Note: 'n'})
    assert resolved(g, {c: Derived(x, Twin())}) == OrderedMap({c: OrderedMap({Unit: 'm/twin'})})


def test_a_copy_carries_only_what_a_kind_says_it_keeps():
    '''Core answers nothing for `Copy`: a kind keeps its value on a copy only by saying so.'''
    g = carrying(x={Unit: 'm', Note: 'n'})
    assert resolved(g, {c: Derived(x, Copy())})[c] == OrderedMap({Unit: 'm'})


def test_the_kinds_ancestry_is_asked_before_the_purposes():
    '''`(Scale, Mint)` beats `(object, Guess)` for a `Narrow` under `Sharp`: kind first.'''
    assert type(answer_for_pair(Derivation, Narrow, Sharp)) is ScaleAny
    assert type(answer_for_pair(Derivation, Note, Sharp)) is GuessAny
    assert answer_for_pair(Derivation, Note, Twin, None) is None


def test_a_source_carrying_nothing_gives_an_empty_entry():
    assert resolved(carrying(), {c: Derived(x, Copy())})[c] == OrderedMap()


def test_a_pair_registered_twice_is_refused():
    with pytest.raises(TypeError, match='import order'):
        @answers((Unit, Twin))
        class Other(Derivation):
            def derived(self, value, mint): return value
    with pytest.raises(TypeError, match='import order'):
        @answers(Unit)
        class OtherWiring(Wiring):
            def wired(self, target, incoming): return incoming


def test_a_derivation_is_answered_per_a_kind_and_a_mint_class():
    '''A `Derivation` is registered for a pair, the second a purpose: a lone class, a mint
    instance or a non-mint in second place is refused.'''
    for registered in (Unit, (Unit, Twin()), (Unit, Unit)):
        with pytest.raises(TypeError):
            @answers(registered)
            class Stray(Derivation):
                def derived(self, value, mint): return value


# ---------------------------------------------------------------- wiring

def test_a_wired_place_keeps_its_own_and_never_gains_the_incomings():
    g = carrying(x={Note: 'n', Unit: 'm'}, y={Unit: 'km'})
    assert resolved(g, {y: Wired(x)})[y] == OrderedMap({Unit: 'km'})


def test_a_wiring_with_nothing_registered_refuses_two_that_differ():
    g = carrying(x={Note: 'n'}, y={Note: 'other'})
    assert [type(v) for v in unresolved(g, {y: Wired(x)})] == [WiredDiffer]
    assert resolved(carrying(x={Note: 'n'}, y={Note: 'n'}), {y: Wired(x)})[y] == OrderedMap({Note: 'n'})


# ---------------------------------------------------------------- the Edit's account

def test_set_places_replaces_the_whole_entry_and_an_empty_one_removes_it():
    g = carrying(x={Unit: 'm', Note: 'n'}, y={Unit: 'km'})
    after = Edit(set_places={x: {Unit: 's'}, y: {}}).applied(g)
    assert after.places == OrderedMap({x: OrderedMap({Unit: 's'})})


def test_a_replay_carries_what_the_op_resolved_whatever_the_graph_now_holds():
    '''The Edit holds the resolved entry, not the relation: replaying it needs no registry.'''
    e = Edit(set_places=resolved(carrying(x={Unit: 'm'}), {c: Derived(x, Twin())}))
    assert e.applied(carrying(x={Unit: 'other'})).places[c] == OrderedMap({Unit: 'm/twin'})


def test_a_place_both_set_and_fresh_is_refused():
    with pytest.raises(ValueError, match='sets and states fresh') as refused:
        Edit(set_places={c: {}}, fresh=frozenset({c})).applied(carrying())
    assert refused.value.violation == SetAndFresh((c,))


@pytest.fixture
def accounting(monkeypatch):
    monkeypatch.setattr(edit_module, 'ACCOUNT_FOR_PLACES', True)


def test_a_new_place_an_edit_says_nothing_of_is_refused(accounting):
    g = carrying()
    made = {W('b'): node(['y'], ['z'])}
    with pytest.raises(ValueError, match='derived, wired or fresh') as refused:
        Edit(insert=made).applied(g)
    assert refused.value.violation == FactsUnaccounted((W('z'),))
    assert Edit(insert=made, fresh=frozenset({W('z')})).applied(g).nodes == (W('a'), W('b'))
    assert W('z') in Edit(insert=made, set_places={W('z'): {Unit: 'm'}}).applied(g).places


def test_a_place_the_graph_names_or_holds_an_entry_for_is_not_new(accounting):
    '''Reading `x` again names nothing new; a place no node names but with an entry is known.'''
    g = carrying(w={Note: 'kept'})
    assert Edit(insert={W('b'): node(['x', 'w'], ['v'])}, fresh=frozenset({W('v')})).applied(g)


def test_off_until_the_ops_state_their_places():
    '''The check is off until every op making places states them (phase 1, steps 3 to 5).'''
    assert edit_module.ACCOUNT_FOR_PLACES is False
    assert Edit(insert={W('b'): node(['y'], ['z'])}).applied(carrying()).nodes == (W('a'), W('b'))


# ---------------------------------------------------------------- an op states its places once

from cottax.core.plan import PrimitiveOp


class Copied(PrimitiveOp):
    '''A toy op: `b` reads a copy of `x` (a new place), made by `mint`.'''
    mint : object
    def _edit(self, graph):   return Edit(insert={W('b'): node(['c'], ['z'])})
    def _places(self, graph): return {c: Derived(x, self.mint)}
    def _fresh(self, graph):  return frozenset({W('z')})


class WiredOnto(PrimitiveOp):
    '''A toy op: a node reads `y` where it read `x`, `y` existing.'''
    def _edit(self, graph):   return Edit(insert={W('b'): node(['y'], ['z'])})
    def _places(self, graph): return {y: Wired(x)}
    def _fresh(self, graph):  return frozenset({W('z')})


def test_an_op_states_its_places_and_the_base_fills_the_edit(accounting):
    '''The op says how its places came about; the base resolves them into the Edit, which
    then accounts for every new place.'''
    g = carrying(x={Unit: 'm', Note: 'n'})
    (edit,) = Copied(Twin()).edits(g)
    assert edit.set_places == OrderedMap({c: OrderedMap({Unit: 'm/twin'})})
    assert edit.fresh == frozenset({W('z')})
    assert Copied(Twin()).apply(g).places[c] == OrderedMap({Unit: 'm/twin'})


def test_an_op_whose_places_do_not_resolve_is_refused_before_its_edit():
    g = carrying(x={Note: 'n'}, y={Note: 'other'})
    with pytest.raises(ValueError, match='answer `Wiring`') as refused:
        WiredOnto().apply(g)
    assert 'refused by' in str(refused.value.__notes__)


# ---------------------------------------------------------------- Cut and Rename state theirs

from cottax.core import Cut, Rename


def test_a_cuts_copy_carries_what_each_kind_keeps_on_a_copy(accounting):
    '''`x` computed by `a`, read by `b`: `b` reads a copy carrying the unit (`(Unit, Copy)`),
    not the note (no answer).'''
    g = Graph({W('a'): node([], ['x']), W('b'): node(['x'], ['y'])}, places={x: {Unit: 'm', Note: 'n'}})
    cut = Cut(x, (W('b'),), Copy())
    assert cut.apply(g).places[cut.copy] == OrderedMap({Unit: 'm'})


def test_a_cut_is_named_by_a_purpose():
    with pytest.raises(TypeError, match='not a `Mint`'):
        Cut(x, (W('b'),), lambda p: W('xx'))


def test_a_rename_onto_a_new_place_copies_and_onto_an_existing_one_wires(accounting):
    g = Graph({W('a'): node(['x'], ['z']), W('b'): node(['y'], ['v'])},
              places={x: {Unit: 'm', Note: 'n'}, y: {Unit: 'km'}})
    fresh = Rename(W('a'), ((x, c),)).apply(g)
    assert fresh.places[c] == OrderedMap({Unit: 'm'})                  # a copy: the unit only
    wired = Rename(W('a'), ((x, y),)).apply(g)
    assert wired.places[y] == OrderedMap({Unit: 'km'})                 # `Unit` keeps the target's


def test_a_rename_merging_two_places_that_differ_is_refused():
    g = Graph({W('a'): node(['x'], ['z']), W('b'): node(['y'], ['v'])},
              places={x: {Note: 'n'}, y: {Note: 'other'}})
    with pytest.raises(ValueError, match='answer `Wiring`'):
        Rename(W('a'), ((x, y),)).apply(g)
