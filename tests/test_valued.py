'''Values on the graph (`cottax.core.valued`): given at inputs, proven, taken apart for a run;
and the generic place-attribute ops they are a case of.'''

import jax.numpy as jnp
import pytest
from graphs import refusals
from toy_places import Segmented

from cottax.core import FunctionalNode, Graph, Rename, Insert, Valid
from cottax.core import SetPlaceAttribute, RemovePlaceAttribute
from cottax.core.frozen import OrderedMap
from cottax.core.plan import Fresh
from cottax.core.refusal_kinds import (
    NoPlaceNamed, PlaceAttributeAlreadySet, PlaceAttributeNotSet, PlaceUnknown,
)
from cottax.core.valued import (
    InputUnvalued, Value, Valued, ValuedButComputed, WithValues, WithoutValues,
    values_of, with_values, without_values,
)


class W(Segmented):
    '''A place as a word.'''
    def __init__(self, word):  self.segments = tuple(word.split('.')) if isinstance(word, str) else tuple(word)
    def __eq__(self, other):   return type(other) is W and other.segments == self.segments
    def __hash__(self):        return hash(self.segments)
    def __repr__(self):        return '.'.join(self.segments)


x, p, y, z = W('x'), W('p'), W('y'), W('z')


class Unit:  '''A kind of the tests' own, carried beside a value.'''

class SetUnit(SetPlaceAttribute):       kind = Unit
class RemoveUnit(RemovePlaceAttribute): kind = Unit


def chain(**places) -> Graph:
    '''`f` reads `x`, `p` and owns `y`; `g` reads `y` and owns `z`. Inputs: `x`, `p`.'''
    return Graph(OrderedMap({W('f'): FunctionalNode((x, p), (y,)), W('g'): FunctionalNode((y,), (z,))}),
                 places={W(k): e for k, e in places.items()})


def kinds(violations) -> list:
    return [type(v) for v in violations]


# ---------------------------------------------------------------- the generic ops

def test_a_place_attribute_is_set_beside_what_the_place_carries_and_taken_off_again():
    g = chain(x={Value: 1.0})
    united = SetUnit({x: 'm', y: 's'}).apply(g)
    assert united.places[x] == OrderedMap({Value: 1.0, Unit: 'm'})
    assert united.places[y] == OrderedMap({Unit: 's'})
    assert RemoveUnit((x, y)).apply(united) == g


def test_a_place_attribute_op_refuses_what_it_cannot_say():
    g = chain(x={Unit: 'm'})
    with pytest.raises(ValueError, match='names no place') as refused:
        SetUnit({})                                                     # refused as it is made
    assert refused.value.violation == NoPlaceNamed()
    assert kinds(refusals(SetUnit({W('nowhere'): 'm'}), g)) == [PlaceUnknown]
    assert kinds(refusals(SetUnit({x: 'km'}), g)) == [PlaceAttributeAlreadySet]       # take it off first
    assert kinds(refusals(RemoveUnit((p,)), g)) == [PlaceAttributeNotSet]


# ---------------------------------------------------------------- giving values

def test_values_are_given_at_inputs_and_proven():
    g = with_values(chain(), {x: 2.0, p: 0.5})
    Valued.prove(g)
    assert values_of(g) == OrderedMap({x: 2.0, p: 0.5})


def test_a_value_is_refused_on_a_place_the_graph_computes_or_one_already_valued():
    g = chain(x={Value: 2.0})
    assert kinds(refusals(WithValues({y: 1.0}), g)) == [ValuedButComputed]
    assert kinds(refusals(WithValues({x: 3.0}), g)) == [PlaceAttributeAlreadySet]
    assert WithValues({x: 3.0}).apply(WithoutValues((x,)).apply(g)).places[x] == OrderedMap({Value: 3.0})


def test_a_graph_is_valued_when_every_input_carries_a_value_and_no_computed_place_does():
    assert kinds(Valued.check(chain(x={Value: 2.0}))) == [InputUnvalued]
    assert InputUnvalued((p,)).message.startswith('(p,) are inputs')
    stale = chain(x={Value: 2.0}, p={Value: 0.5}, y={Value: 9.0})        # by hand: edits are free
    assert kinds(Valued.check(stale)) == [ValuedButComputed]


def test_an_input_that_comes_to_be_computed_keeps_its_value_until_valued_is_proven():
    '''Edits never drop a fact by themselves: inserting a node computing `p` leaves its value,
    and only proving `Valued` refuses it.'''
    g = with_values(chain(), {x: 2.0, p: 0.5})
    computed = Insert({W('h'): FunctionalNode((), (p,))}).apply(g)
    Valid.prove(computed)
    assert kinds(Valued.check(computed)) == [ValuedButComputed]


# ---------------------------------------------------------------- what edits do with a value

def test_a_moved_input_keeps_its_value_and_a_copied_one_has_none():
    '''`f` alone reads `x`: renamed, it is moved, value and all. With `g` also reading `x`,
    the new place is another input, and it is valued by hand.'''
    g = with_values(chain(), {x: 2.0, p: 0.5})
    moved = Rename(W('f'), ((x, W('x2')),)).apply(g)
    assert values_of(moved) == OrderedMap({W('x2'): 2.0, p: 0.5})
    Valued.prove(moved)

    shared = with_values(Graph(OrderedMap({W('f'): FunctionalNode((x,), (y,)), W('g'): FunctionalNode((x,), (z,))})),
                         {x: 2.0})
    copied = Rename(W('f'), ((x, W('x2')),)).apply(shared)
    assert kinds(Valued.check(copied)) == [InputUnvalued]


def test_wiring_two_inputs_with_different_values_is_refused():
    g = Graph(OrderedMap({W('f'): FunctionalNode((x,), (y,)), W('g'): FunctionalNode((p,), (z,))}),
              places={x: {Value: 1.0}, p: {Value: 2.0}})
    with pytest.raises(ValueError, match='answer `Wiring`'):
        Rename(W('f'), ((x, p),)).apply(g)


# ---------------------------------------------------------------- taken apart for a run

def test_without_values_strips_every_value_keeps_the_rest_and_is_remembered():
    g = SetUnit({x: 'm'}).apply(with_values(chain(), {x: 2.0, p: 0.5}))
    bare = without_values(g)
    assert bare.places == OrderedMap({x: OrderedMap({Unit: 'm'})})
    assert without_values(g) is bare                                    # its proofs reused
    plain = chain()
    assert without_values(plain) is plain


def test_an_array_value_proves_moves_and_is_taken_apart():
    '''Proofs are remembered on the graph object, so an array works throughout; only hashing
    and comparing two valued graphs need phase 2.'''
    a = jnp.arange(3.0)
    g = with_values(chain(), {x: a, p: 0.5})
    Valued.prove(g)
    moved = Rename(W('f'), ((x, W('x2')),)).apply(g)
    assert values_of(moved)[W('x2')] is a
    Valid.prove(without_values(g))
    hash(without_values(g))                                             # no array left in it


def test_a_fresh_place_is_unvalued():
    g = with_values(chain(), {x: 2.0, p: 0.5})
    more = Insert({W('h'): FunctionalNode((W('q'),), (W('r'),))}, made={W('q'): Fresh()}).apply(g)
    assert [v.places for v in Valued.check(more)] == [(W('q'),)]
