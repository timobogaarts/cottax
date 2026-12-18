'''`Driving` and `Running`: driving a model's problems, and running it on values written by
name or read from a caller's structures, as a surface's methods.'''

from collections.abc import Callable, Collection, Iterator, Mapping
from typing import Any

from ...core import Label, Minting, Graph, Place, PlaceToPlace, Rules, enclosers, owns_inside, Dependencies, Nesting
from ...core.conditional import AssignDriver, DriverChoice, role_placements
from ...core.conditional import ConditionItself, DriverFamily, Role
from ...core.frozen import AbstractVar, OrderedMap, answer, choice
from ..surface.interface import Part
from ..surface.interface_types import Surface
from .interface_types import Model
from .refusals import InsideOnly, NoRoleAt, NotAnInput, NotAnUnknown, NotDriverData, TakesNoValue
from .drive import Drive
from .structures import (Assessed, Inputs, Slot, read_from as _read_from, slots,
                         write_back as _write_back, write_role as _write_role)
from .values import GraphWithValues, run as _run
from .walk import Runnable


@choice(Part)
class Driving(Part):
    '''Driving problems: one by a family (`assign`), or every undriven one by the first of the
    implementations accepting it (`drive`); each role's places named by the role.'''

    def assign(self, problem: Label, family: type[DriverFamily], optional: Collection[type[Role]] = ()
               ) -> AssignDriver:
        '''The problem driven by `family`, each of its roles' places named by the role, read
        off the problem when the op is applied; `optional` the optional roles wired, a report
        asked for (`Steps`) or a datum given (`Scales`).'''
        return AssignDriver(problem, DriverChoice(family, tuple(optional)))

    def drive(self, *implementations: Any, optional: Collection[type[Role]] = ()) -> Drive:
        '''Every undriven problem driven by the family of the first of `implementations`
        accepting it, each role of `optional` wired where that family lists it optional; a problem driven
        already implemented by the first serving its family.'''
        return Drive(implementations, tuple(optional))


class Results(Mapping):
    '''Every place `run` gives a value, read by any name the surface reads: `out['y_1']`,
    `out[V.y_1]`, or the place itself; a driver's datum or report by role at an unknown,
    `out[Trajectory, 'x']`. `out.into(state)` writes them into a structure, `out.into(history,
    Trajectory)` a role's at each unknown's place.'''

    def __init__(self, values: OrderedMap, surface: Surface, graph: Graph) -> None:
        self._values, self._surface, self._graph = values, surface, graph

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, tuple) and len(key) == 2 and isinstance(key[0], type) \
                and issubclass(key[0], Role):
            return self._value(self._at_role(*key))
        exact = isinstance(key, self._surface.locator.places)
        return self._value(key if exact else self._surface.place(key, role='a result'))

    def _value(self, place: Any) -> Any:
        '''The value at `place`; refused saying why where the run gives none because it is inside
        an encloser not readable outside.'''
        if place in self._values:
            return self._values[place]
        for p in enclosers(self._graph.definitions):
            if not self._graph[p].inside_readable_outside and (
                    place in owns_inside(self._graph[p])
                    or place in Nesting.of(self._graph).interior(p).owned_variables):
                raise InsideOnly(place, p).raised
        return self._values[place]

    def _at_role(self, role: type, written: Any) -> Any:
        '''Where the problem owning the unknown written has `role`: at that unknown, or, per
        problem, at its one place.'''
        unknown = self._surface.place(written, role=f'out[{role.__name__}, ...]')
        owner = Dependencies.of(self._graph).owner.get(unknown)
        for place, problem, at in role_placements(self._graph, role):
            if problem == owner and at in (unknown, ConditionItself):
                return place
        raise NoRoleAt(role.__name__, unknown).raised

    def __iter__(self) -> Iterator:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        return f'Results({self._values!r})'

    def into(self, state: Any, key: type = Inputs) -> Any:
        '''`state` with each place the run computed written where the state holds it, an input
        never; under a per-unknown role, that role's value at each unknown's place (at what a
        copy copies), as `read_from` reads it.'''
        if key is Inputs:
            return _write_back(self._graph, state, self._values)
        return _write_role(self._graph, state, self._values, key, self._surface._at(self._graph))


class Running(Part):
    '''
    A model run on values written by name (`values`) or read from a caller's structures
    (`read_from`), each keyed by `Inputs` or a driver's role: `run(model, values, read_from)`,
    through `valued`. A datum of a per-unknown role is read in a structure at its unknown's
    place, or, the unknown a copy by this surface's `copies`, at what it copies.
    '''

    copies : AbstractVar[PlaceToPlace]
    '''Where a cut's copy of a place goes: a copy's datum is read at what it copies.'''

    def valued(self, model: Graph | Model, values: Mapping[type, Mapping[Any, Any]] = OrderedMap(),
               read_from: Mapping[type, Any] = OrderedMap(), *,
               proof: type[Rules] = Runnable) -> GraphWithValues:
        '''
        `model` (a graph, or a `Model`: a `Declared`), proved a `proof` (a rule group), with a
        value at each boundary input, from exactly one source: the declaration's own values;
        `values`, by name, `{Inputs: {'x': 1.}, Start: {'z_1': 5., s.copy('y_2'): 1.}}`, a
        driver's data by role and unknown, a per-condition role at any one unknown of its
        problem; or `read_from`, a structure per key, `{Inputs: state, Start: state}`.
        Refused: a value nothing reads, a place given twice, a key that is no problem's
        unknown, a role its driver does not take, and any input left without a value.
        '''
        return self.assess(model, values, read_from, proof=proof).valued()

    def assess(self, model: Graph | Model, values: Mapping[type, Mapping[Any, Any]] = OrderedMap(),
               read_from: Mapping[type, Any] = OrderedMap(), *,
               proof: type[Rules] = Runnable) -> Assessed:
        '''
        `valued`'s lookup, stopped before holding it to one value per input: an input without
        a value and a place given twice are asked of what it returns, and refused by its
        `valued()`. The other refusals are a caller's errors, and raise here. What `read_from`
        holds that no run takes is asked of it too, and no refusal: `unread`, `overwritten`.
        '''
        declared, nesting = _model(model)
        inputs = nesting.boundary_inputs
        table = slots(nesting, self._at(nesting))
        given = [(p, v, 'the declaration') for p, v in (declared.given.items() if declared is not None else ())
                 if p in inputs]
        by_name = [(self._slot(nesting, table, key, written), value,
                    f'values[{key.__name__}][{written!r}]')
                   for key, written_values in values.items()
                   for written, value in written_values.items()]
        return Assessed(nesting, proof, table, (*given, *by_name, *_read_from(nesting, table, read_from)), read_from)

    def _at(self, graph: Graph) -> Callable[[Any], Any]:
        '''Where an unknown's datum sits in a structure: at what it copies, by this surface's
        `copies`, else at the unknown itself.'''
        copied = {self.copies(p): p for p in graph.variables
                  if answer(Minting, p, None) is not None}
        return lambda unknown: copied.get(unknown, unknown)

    def _slot[N: Label, V: Place](self, graph: Graph[N, V], table: tuple[Slot[V, N], ...], key: type, written: Any) -> V:
        '''The open slot of `table` a name written under `key` gives: an input itself, or the
        datum of the problem owning the unknown written, at that unknown or, per condition, at
        any. Refused with why it gives none.'''
        if key is Inputs:
            place = self.place(written, role='an input')
            if place not in graph.boundary_inputs:
                raise NotAnInput((place,)).raised
            return place
        unknown = self.place(written, role=f'`values[{key.__name__}]`')
        at = Dependencies.of(graph).owner.get(unknown)
        node = graph[at] if at is not None else None
        if node is None or unknown not in owns_inside(node):
            why = ('which nothing owns' if node is None else
                   f'which {at!r} computes and does not determine')
            raise NotAnUnknown(key.__name__, unknown, why).raised
        found = [t for t in table if t.key is key and t.problem == at and t.unknown in (unknown, None)]
        if not found:
            why = ('which no driver answers' if node.driver is None else
                   f'whose driver takes {", ".join(r.__name__ for r in node.driver.data)}')
            raise NotDriverData(at, key.__name__, why).raised
        if found[0].place not in graph.boundary_inputs:
            raise TakesNoValue(at, key.__name__, found[0].place).raised
        return found[0].place

    def run(self, model: Graph | Model, values: Mapping[type, Mapping[Any, Any]] = OrderedMap(),
            read_from: Mapping[type, Any] = OrderedMap()) -> Results:
        '''`model` run, valued as `valued` says: every place's value, read by name.'''
        return Results(_run(self.valued(model, values, read_from)), self, _model(model)[1])


def _model(model: Graph | Model
           ) -> tuple[Model | None, Graph]:
    '''A graph or a `Model`: the model if it is one, and the graph.'''
    declared = None if isinstance(model, Graph) else model
    return declared, model.graph if declared is not None else model
