'''`Driving` and `Running`: driving a model's problems, and running it on values written by
name or read from a caller's structures, as a surface's methods.'''

from collections.abc import Collection, Mapping
from typing import Any

from ...core import Graph, Label, Rules
from ...core.conditional import AssignDriver, DriverChoice, DriverFamily, Role
from ...core.frozen import OrderedMap, choice
from ..surface.interface import Part
from .drive import Drive
from .interface_types import Model
from .structures import Assessed, Inputs, Results, place_given, read_from as _read_from, slots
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


@choice(Part)
class Running(Part):
    '''
    A model run on values written by name (`values`) or read from a caller's structures
    (`read_from`), each keyed by `Inputs` or a driver's role: `run(model, values, read_from)`,
    through `valued`. A datum of a per-unknown role is read in a structure at its unknown's
    place, or, the unknown a cut's copy, at what it copies.
    '''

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
        declared, graph = _model(model)
        inputs, table = graph.boundary_inputs, slots(graph)
        given = [(p, v, 'the declaration') for p, v in (declared.given.items() if declared is not None else ())
                 if p in inputs]
        by_name = [(place_given(graph, table, key, self.place(written, role=_role(key))), value,
                    f'values[{key.__name__}][{written!r}]')
                   for key, written_values in values.items()
                   for written, value in written_values.items()]
        return Assessed(graph, proof, table, (*given, *by_name, *_read_from(graph, table, read_from)),
                        read_from)

    def run(self, model: Graph | Model, values: Mapping[type, Mapping[Any, Any]] = OrderedMap(),
            read_from: Mapping[type, Any] = OrderedMap()) -> Results:
        '''`model` run, valued as `valued` says: every place's value, read by name.'''
        return Results(_run(self.valued(model, values, read_from)), self.place, _model(model)[1])


def _role(key: type) -> str:
    '''What a name written under `key` is, for a refusal.'''
    return 'an input' if key is Inputs else f'`values[{key.__name__}]`'


def _model(model: Graph | Model
           ) -> tuple[Model | None, Graph]:
    '''A graph or a `Model`: the model if it is one, and the graph.'''
    declared = None if isinstance(model, Graph) else model
    return declared, model.graph if declared is not None else model
