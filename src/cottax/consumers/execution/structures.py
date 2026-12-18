'''
What a run takes and where a caller keeps it: `slots`, each boundary input with the key it is
given under and its place in a caller's structure; `read_from` reads them there, `valued_once`
holds the values found to one per input, `Assessed` keeps them for asking; `write_back` writes what a run computed where a
structure holds it; `Results`, a run's values, asked for by name or by role. Exact places alone:
what a name means is the caller's.
'''

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from typing import Any, NamedTuple

from ...core import (
    Copy, Dependencies, Graph, Label, Nesting, Place, Rules, answer_for_places, comparable,
    drivers_in, enclosers, mint_of, owns_inside, unminted,
)
from ...core.conditional import ConditionItself, Role, role_placements
from ...core.frozen import Frozen, OrderedMap
from .interface import DataStructure
from .refusals import (
    InsideOnly, NoneTakes, NoRoleAt, NoSlotFor, NotAnInput, NotAnUnknown, NotDriverData,
    TakesNoValue, Unvalued, ValuedTwice,
)
from .values import GraphWithValues


class Inputs:
    '''The key for a variable's own value, by name or in a structure, beside a driver's roles:
    `s.run(model, {Inputs: {'x': 1.0}}, read_from={Inputs: state})`. Not a role.'''


class Slot[V: Place, N: Label](NamedTuple):
    '''A place a run takes a value at, under `key`, for `unknown` of `problem`, at `at` in a
    structure: an input at itself; a per-condition datum for no unknown, at none.'''
    place   : V
    key     : type
    problem : N | None = None
    unknown : V | None = None
    at      : V | None = None

    @property
    def how(self) -> str:
        '''How a caller gives it, by name.'''
        if self.key is Inputs:
            return f'`values[Inputs]` at {self.place!r}'
        return (f'`values[{self.key.__name__}]` at '
                f'{self.unknown if self.unknown is not None else f"any unknown of {self.problem!r}"!r} '
                f'({self.place!r})')


def address[V: Place](unknown: V) -> V:
    '''Where a caller's structure holds what stands for `unknown`: at what it copies (`^copy.y` at
    `y`), else at itself.'''
    while isinstance(mint_of(unknown), Copy):
        unknown = unminted(unknown)
    return unknown


def slots[N: Label, V: Place](graph: Graph[N, V]) -> tuple[Slot[V, N], ...]:
    '''Every place a run of `graph` takes a value at, by what the caller calls it: each driver
    datum, also one it computes (a warm start), then each boundary input. A place two problems
    take is there twice.'''
    roles = dict.fromkeys(r for driver in drivers_in(graph).values() for r in driver.data)
    return (*(Slot(place, role, problem, u, None if u is None else address(u))
              for role in roles for place, problem, u in _by_unknown(graph, role)),
            *(Slot(p, Inputs, at=p) for p in graph.boundary_inputs))


def _by_unknown[N: Label, V: Place](graph: Graph[N, V], role: type
                                    ) -> tuple[tuple[V, N, V | None], ...]:
    '''Each place a driven problem takes or reports `role` at, with the unknown it stands for:
    `None` where it stands for none (the problem as a whole), so a caller's structure keeps it
    nowhere.'''
    return tuple((place, problem, subject if subject in owns_inside(graph[problem]) else None)
                 for place, problem, subject in role_placements(graph, role))


def place_given[N: Label, V: Place](graph: Graph[N, V], table: tuple[Slot[V, N], ...], key: type,
                                    at: V) -> V:
    '''The input a value given under `key` for `at` goes to: `at` itself under `Inputs`; under a
    role, the datum of the problem determining `at`, at that unknown or, per condition, at any.
    Refused with why there is none.'''
    if key is Inputs:
        if at not in graph.boundary_inputs:
            raise NotAnInput((at,)).raised
        return at
    problem = Dependencies.of(graph).owner.get(at)
    node = graph[problem] if problem is not None else None
    if node is None or at not in owns_inside(node):
        why = ('which nothing owns' if node is None else
               f'which {problem!r} computes and does not determine')
        raise NotAnUnknown(key.__name__, at, why).raised
    found = [s for s in table if s.key is key and s.problem == problem and s.unknown in (at, None)]
    if not found:
        why = ('which no driver answers' if node.driver is None else
               f'whose driver takes {", ".join(r.__name__ for r in node.driver.data)}')
        raise NotDriverData(problem, key.__name__, why).raised
    if found[0].place not in graph.boundary_inputs:
        raise TakesNoValue(problem, key.__name__, found[0].place).raised
    return found[0].place


def read_from[N: Label, V: Place](graph: Graph[N, V], table: tuple[Slot[V, N], ...],
                                  structures: Mapping[type, Any]) -> tuple[tuple[V, Any, str], ...]:
    '''
    Each value a structure of `structures` gives an open slot of `table`, where its key reads
    it: under `Inputs`, an input where the structure holds it; under a role whose places stand
    for unknowns, the datum at its unknown's place. What a structure holds beyond is never
    asked; a slot holding `None` gives nothing. Refused: a role no driver takes, one whose
    places stand for no unknown (one per condition).
    '''
    structure = answer_for_places(DataStructure, graph)
    open_ = set(graph.boundary_inputs)
    found = []
    for key, state in structures.items():
        if not (taken := [s for s in table if s.key is key]) and key is not Inputs:
            raise NoneTakes(key.__name__).raised
        if key is not Inputs and any(s.unknown is None for s in taken):
            raise NoSlotFor(key.__name__).raised
        for s in taken:
            if s.place in open_ and structure.holds(state, s.at) and \
                    (v := structure.read(state, (s.at,))[s.at]) is not None:
                found.append((s.place, v, f'read_from[{key.__name__}] at {s.at!r}'
                              + ('' if s.unknown in (None, s.at) else f', for {s.unknown!r}')))
    return tuple(found)


def unasked[N: Label, V: Place](graph: Graph[N, V], table: tuple[Slot[V, N], ...],
                                structures: Mapping[type, Any]) -> tuple[V, ...]:
    '''
    What `read_from` never asks of `structures`: each place one holds a value at that no open
    slot of its key reads, at it, inside it or holding it. A place one key reads and another
    does not, the same structure given under both, is asked.
    '''
    structure = answer_for_places(DataStructure, graph)
    open_ = set(graph.boundary_inputs)
    held, asked = {}, set()
    for key, state in structures.items():
        ats = [s.at for s in table if s.key is key and s.place in open_]
        for place in structure.places(state):
            held[place] = None
            if any(comparable(place, at) for at in ats):
                asked.add(place)
    return tuple(p for p in held if p not in asked)


def unvalued[N: Label, V: Place](table: tuple[Slot[V, N], ...], inputs: tuple[V, ...],
                                 given: Collection[V]) -> tuple[Slot[V, N], ...]:
    '''The slot to give each input not in `given`, once however many rows it has: its first.'''
    return tuple(next(s for s in table if s.place == p) for p in inputs if p not in given)


def valued_once[N: Label, V: Place](table: tuple[Slot[V, N], ...], inputs: tuple[V, ...],
                                    candidates: Iterable[tuple[V, Any, str]]) -> OrderedMap[V, Any]:
    '''The one value at each input: refused, a place proposed twice (`ValuedTwice`, naming both
    sources) and an input none is proposed for (`Unvalued`, saying how to give it).'''
    given, sources = {}, {}
    for place, value, source in candidates:
        if place in sources:
            raise ValuedTwice(place, (sources[place], source)).raised
        given[place], sources[place] = value, source
    if missing := unvalued(table, inputs, given):
        raise Unvalued('; '.join(s.how for s in missing)).raised
    return OrderedMap((p, given[p]) for p in inputs)


class Assessed[N: Label, V: Place](Frozen):
    '''
    A model's values looked up and not yet held to one per input: what `valued` refuses is
    asked here (`missing`, `twice`), or refused by asking for them (`valued()`); and what the
    structures read from hold that no run takes (`unread`, `overwritten`), which is not refused.
    '''

    graph      : Graph[N, V]
    proof      : type[Rules]
    table      : tuple[Slot[V, N], ...]
    candidates : tuple[tuple[V, Any, str], ...]
    structures : Mapping[type, Any]

    @property
    def nesting(self) -> Graph[N, V]:
        return self.graph

    @property
    def _inputs(self) -> tuple[V, ...]:
        return self.nesting.boundary_inputs

    @property
    def _proposed(self) -> dict[V, tuple[str, ...]]:
        '''Who proposed each place, in the order proposed.'''
        proposed: dict[V, tuple[str, ...]] = {}
        for place, _, source in self.candidates:
            proposed[place] = (*proposed.get(place, ()), source)
        return proposed

    @property
    def missing(self) -> tuple[Slot[V, N], ...]:
        '''The slot to give each input that has no value, `.how` saying how.'''
        return unvalued(self.table, self._inputs, self._proposed)

    @property
    def twice(self) -> OrderedMap[V, tuple[str, ...]]:
        '''Each place proposed more than once, with every source proposing it.'''
        return OrderedMap((p, s) for p, s in self._proposed.items() if len(s) > 1)

    @property
    def sources(self) -> OrderedMap[V, str]:
        '''Where each place's value comes from; one given twice, the first.'''
        return OrderedMap((p, s[0]) for p, s in self._proposed.items())

    def _computed(self, place: V) -> bool:
        return any(comparable(place, o) for o in self.nesting.owned_variables)

    @property
    def unread(self) -> tuple[V, ...]:
        '''What the structures hold that nothing reads and the graph does not compute.'''
        return tuple(p for p in unasked(self.nesting, self.table, self.structures) if not self._computed(p))

    @property
    def overwritten(self) -> tuple[V, ...]:
        '''What the structures hold that nothing reads and the graph computes: given, then discarded.'''
        return tuple(p for p in unasked(self.nesting, self.table, self.structures) if self._computed(p))

    def valued(self) -> GraphWithValues:
        '''The graph, proved, with its one value per input; refused as `Running.valued` says.'''
        found = valued_once(self.table, self._inputs, self.candidates)
        self.proof.prove(self.graph)
        return GraphWithValues(self.graph, found)


def write_back[V: Place](graph: Graph[Any, V], state: Any,
                         values: Mapping[V, Any]) -> Any:
    '''`state` with each place `graph` computes written where the state holds it, its value
    from `values` (a run's); an input is never written.'''
    structure = answer_for_places(DataStructure, graph)
    return structure.write(state, OrderedMap(
        (p, values[p]) for p in graph.owned_variables
        if p in values and structure.holds(state, p)))


def write_role[V: Place](graph: Graph[Any, V], state: Any, values: Mapping[V, Any],
                         role: type) -> Any:
    '''`state` with the value of each place a driver takes or reports `role` at, written at
    its unknown's `address` where the state holds it. Refused: a
    role no driver has, one whose places stand for no unknown (one per condition).'''
    if not (found := _by_unknown(graph, role)):
        raise NoneTakes(role.__name__).raised
    if any(u is None for _, _, u in found):
        raise NoSlotFor(role.__name__).raised
    structure = answer_for_places(DataStructure, graph)
    return structure.write(state, OrderedMap(
        (address(u), values[p]) for p, _, u in found
        if p in values and structure.holds(state, address(u))))


class Results[V: Place](Mapping):
    '''
    Every place `run` gives a value, asked for by any name `read` reads (a surface's `place`):
    `out['y_1']`, `out[V.y_1]`, or the place itself; a driver's datum or report by role at an
    unknown, `out[Trajectory, 'x']`. `out.into(state)` writes them into a structure,
    `out.into(history, Trajectory)` a role's at each unknown's place.
    '''

    def __init__(self, values: Mapping[V, Any], read: Callable[..., V], graph: Graph[Any, V]) -> None:
        self._values, self._read, self._graph = values, read, graph

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, tuple) and len(key) == 2 and isinstance(key[0], type) \
                and issubclass(key[0], Role):
            role, written = key
            place = self._at_role(role, self._read(written, role=f'out[{role.__name__}, ...]'))
        else:
            place = self._read(key, role='a result')
        if place not in self._values:
            self._refuse_inside(place)
        return self._values[place]

    def _refuse_inside(self, place: V) -> None:
        '''Refuses `place` where the run gives it no value because it is inside an encloser not
        readable outside.'''
        for p in enclosers(self._graph.definitions):
            if not self._graph[p].inside_readable_outside and (
                    place in owns_inside(self._graph[p])
                    or place in Nesting.of(self._graph).interior(p).owned_variables):
                raise InsideOnly(place, p).raised

    def _at_role(self, role: type[Role], unknown: V) -> V:
        '''Where the problem determining `unknown` has `role`: at that unknown, or, per problem,
        at its one place.'''
        owner = Dependencies.of(self._graph).owner.get(unknown)
        for place, problem, at in role_placements(self._graph, role):
            if problem == owner and at in (unknown, ConditionItself):
                return place
        raise NoRoleAt(role.__name__, unknown).raised

    def __iter__(self) -> Iterator[V]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        return f'Results({self._values!r})'

    def into(self, state: Any, key: type = Inputs) -> Any:
        '''`state` with each place the run computed written where the state holds it, an input
        never; under a per-unknown role, that role's value at each unknown's `address`, where
        `read_from` reads it.'''
        if key is Inputs:
            return write_back(self._graph, state, self._values)
        return write_role(self._graph, state, self._values, key)


__all__ = ['Inputs', 'Slot', 'address', 'slots', 'place_given', 'read_from', 'unasked', 'unvalued', 'valued_once', 'Assessed', 'write_back', 'write_role', 'Results']
