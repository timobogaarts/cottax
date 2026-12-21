'''A graph as JSON: `write_json` and `read_json`.'''

import dataclasses
import sys
from collections.abc import Callable, Iterator
from typing import Any

from ...core import (
    FunctionalNode, Label, Graph, NodeDefinition, Place, Violation,
    answer_for_labels, answer_for_places, first, Valid,
)
from ...core.frozen import (
    Frozen, OrderedMap, answer, answer_for_class, answered, answers, checked, dotted, violations,
)
from ...core import Condition, ConditionalNode
from ...core.conditional import Driver
from ...core.implementation import Implementation, check_implementation_fits, implementation_of, implemented


from .interface import AttributeSpelling, LabelCodec, PlaceCodec, Spelling
from .interface_types import Json, Reader, Writer
from .refusals import (
    Inconsistent, NotAGraph, NotLoaded, Unexportable, UnknownAttribute, UnknownCodec, UnknownKind,
)


FORMAT, VERSION = 'cottax.graph', 4
'''Version 4 renames: an algebraic condition is written as kind `'algebraic'` (was
`'relational'`), and the modules a `module:qualname` names moved with `cottax.algebraic` and
`cottax.core.implementation`; a version 3 file is refused, not read under the old names.
Version 3 added the places table (`place_attributes`).'''

IMPLEMENTED = 'implemented'
'''The kind a node carrying what runs it is written as: the bare node, and the implementation.'''

DRIVEN = 'driven'
'''The kind a condition node carrying a driver is written as: the condition without it, the
family by name, and each role's places with its name.'''

def loaded(name: str) -> object:
    '''What `module:qualname` names, among the modules already imported: a file imports
    nothing unless a `resolve` handed in does.'''
    module, _, qualname = name.partition(':')
    if module not in sys.modules:
        raise NotLoaded(name, module).raised
    return _lookup(module, qualname)


def by_word[A: Spelling | AttributeSpelling | PlaceCodec | LabelCodec](interface: type[A], word: str) -> dict[str, A]:
    '''Each registered `interface` answer by its `word`: what a file names it by.'''
    return {getattr(a, word): a for a in answered().get(interface, {}).values()}


# ---------------------------------------------------------------- reading and writing

def read_json(data: dict, resolve: Callable[[str], object] = loaded) -> Graph:
    '''
    The graph `data` spells, every rule asked of it: places and node names by the codecs
    registered under the file's tags, each node by the spelling registered for its kind; a
    name resolved by `resolve`.
    '''
    if (data.get('format'), data.get('version')) != (FORMAT, VERSION):
        raise NotAGraph(data.get('format'), data.get('version'), FORMAT, VERSION).raised
    codecs = []
    for interface, header in ((PlaceCodec, 'places'), (LabelCodec, 'labels')):
        if (codec := by_word(interface, 'tag').get(data.get(header))) is None:
            raise UnknownCodec(interface.__qualname__, data.get(header)).raised
        codecs.append(codec)
    places, labels = codecs
    names = NodeReader(places, labels, resolve, None)
    definitions = []
    for entry in data['nodes']:
        r    = NodeReader(places, labels, resolve, labels.read_label(entry['name'], names))
        definitions.append((r.name, r.node(entry['definition'])))
    within = ((names.label(i), names.label(o)) for i, o in data['within'])
    graph  = Graph(OrderedMap(definitions), OrderedMap(within),
                   OrderedMap(names.attributes(entry) for entry in data['place_attributes']))
    Valid.prove(graph)                    # the file is refused at the door, as a graph
    return graph


def check_codec[N: Label, V: Place](graph: Graph[N, V], implementations: bool) -> Iterator[Violation]:
    '''One registered codec writes every node name, and one every place. A graph with no
    node has no place either, so it is refused once.'''
    yield from violations(answer_for_labels, LabelCodec, graph)
    if graph.nodes:
        yield from violations(answer_for_places, PlaceCodec, graph)


def check_nodes_write[N: Label, V: Place](graph: Graph[N, V], implementations: bool) -> Iterator[Violation]:
    '''Each node writes: the check is the writing, so the two cannot disagree.'''
    if any(True for _ in check_codec(graph, implementations)):
        return
    places, labels = answer_for_places(PlaceCodec, graph), answer_for_labels(LabelCodec, graph)
    for name in graph.nodes:
        try:
            _json_for_node(graph, name, places, labels, implementations)
        except _Refused as refused:
            yield refused.violation


def _json_for_node[N: Label, V: Place](graph: Graph[N, V], name: N, places: PlaceCodec[V],
                                       labels: LabelCodec[N], implementations: bool) -> Json:
    '''The binding at `name`; raises `_Refused` where it does not write.'''
    w = NodeWriter(places, labels, implementations, name)
    return {'name': w.label(name), 'definition': w.node(graph[name])}


def check_places_write[N: Label, V: Place](graph: Graph[N, V], implementations: bool) -> Iterator[Violation]:
    '''What each place carries writes, by the spelling registered for its kind: one with
    none is refused, never left out.'''
    if any(True for _ in check_codec(graph, implementations)):
        return
    places, labels = answer_for_places(PlaceCodec, graph), answer_for_labels(LabelCodec, graph)
    for place, attributes in graph.places.items():
        try:
            NodeWriter(places, labels, implementations, place).attributes(place, attributes)
        except _Refused as refused:
            yield refused.violation


@checked(check_codec, check_nodes_write, check_places_write)
def write_json[N: Label, V: Place](graph: Graph[N, V], implementations: bool = True) -> dict:
    '''A graph written as JSON, ready for `json.dump`: each binding its name and its
    definition, places by the registered codecs, and what each place carries by its kind's
    spelling. With `implementations=False`, no implementations; what places carry is written
    either way. Each node is written twice: once by the check, once here.'''
    places, labels = answer_for_places(PlaceCodec, graph), answer_for_labels(LabelCodec, graph)
    label = NodeWriter(places, labels, implementations, None).label
    return {'format': FORMAT, 'version': VERSION,
            'places': places.tag, 'labels': labels.tag,
            'nodes': [_json_for_node(graph, n, places, labels, implementations) for n in graph.nodes],
            'within': [[label(i), label(o)] for i, o in graph.within.items()],
            'place_attributes': [NodeWriter(places, labels, implementations, p).attributes(p, a)
                                 for p, a in graph.places.items()]}


# ---------------------------------------------------------------- what a spelling writes and reads through

class _Refused(Exception):
    '''Carries a violation out of the writer, to the check that yields it.'''

    def __init__(self, violation: Violation) -> None:
        self.violation = violation


class NodeWriter[N: Label, V: Place](Frozen):
    '''A `Writer`: the node bound at `name`, through the codecs.'''

    place_codec     : PlaceCodec[V]
    label_codec     : LabelCodec[N]
    implementations : bool
    name            : N

    def places(self, places: tuple[V, ...]) -> list:    return [self.place(p) for p in places]

    def place(self, place: V) -> Json:
        '''Through the codec; what it refuses is refused, anything else in a spelling raises.'''
        try:
            return self.place_codec.write_place(place, self)
        except Exception as e:
            raise self.refuse(repr(place), f'the codec refuses it ({type(e).__name__}: {e})') from e

    def label(self, name: N) -> Json:
        try:
            return self.label_codec.write_label(name, self)
        except Exception as e:
            raise self.refuse(repr(name), f'the codec refuses it ({type(e).__name__}: {e})') from e

    def refuse(self, what: str, reason: str) -> _Refused:
        return _Refused(Unexportable(self.name, what, reason))

    def node(self, node: NodeDefinition[V]) -> dict:
        '''`node` by its final's spelling; one carrying what runs it as that around the bare
        node, or, without implementations, as the bare node. A spelling writes a node's
        fields, so any other attribute is refused, where it would be dropped.'''
        if node.attributes:
            if others := [k.__name__ for k in node.attributes if k is not Implementation]:
                raise self.refuse(', '.join(others), 'an attribute this format has no spelling for')
            bare = self.node(dataclasses.replace(node, attributes={}))
            if not self.implementations:
                return bare
            return {'kind': IMPLEMENTED, 'node': bare,
                    'implementation': self.implementation(implementation_of(node))}
        if isinstance(node, ConditionalNode) and node.driver is not None:
            return {'kind': DRIVEN, **self.driver(node)}
        subject = node.condition if isinstance(node, ConditionalNode) else node   # by its condition
        if (spelling := answer(Spelling, subject, None)) is None:
            raise self.refuse(dotted(type(subject)),
                              'no spelling is registered for its class: import the module that '
                              'registers one (a feature registers its own when its `consumers` '
                              'is imported)')
        return {'kind': spelling.kind, **spelling.write(subject, self)}

    def attributes(self, place: V, attributes: Any) -> list:
        '''A place and what it carries: each kind by its spelling's `key`, its value by the
        spelling.'''
        spelled = {}
        for kind, value in attributes.items():
            if (spelling := answer_for_class(AttributeSpelling, kind, None)) is None:
                raise self.refuse(kind.__name__, 'no spelling is registered for this kind of '
                                  'attribute: import the module that registers one, register '
                                  'one, or take it off first')
            spelled[spelling.key] = spelling.write(value, self)
        return [self.place(place), spelled]

    def driver(self, node: NodeDefinition[V]) -> dict:
        '''A driven node: the condition without its driver, then the driver: its family by
        name, and a list of roles by name with their places.'''
        driver = node.driver
        if (family := reference(driver.family)) is None:
            raise self.refuse(driver.family.__qualname__, 'a driver family with no module-level name')
        return {'condition': self.node(dataclasses.replace(node, driver=None)), 'family': family,
                'places': [{'role': r.__qualname__, 'places': self.places(ps)}
                           for r, ps in driver.places.items()]}

    def implementation(self, obj: object) -> dict:
        '''By name, or a dataclass as a value.'''
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            return self.value(obj)
        if (ref := reference(obj)) is None:
            raise self.refuse(repr(obj), 'neither reachable by a module-level name nor a dataclass '
                              'of scalars; pickle it, or export without implementations')
        return {'ref': ref}

    def value(self, obj: object) -> dict:
        '''A dataclass as its class and fields, each a JSON scalar or such a value again.'''
        if (cls := reference(type(obj))) is None:
            raise self.refuse(type(obj).__qualname__, 'a class with no module-level name')
        def field(v: object) -> Json:
            if v is None or isinstance(v, (bool, int, float, str)):
                return v
            if dataclasses.is_dataclass(v) and not isinstance(v, type):
                return self.value(v)
            raise self.refuse(f'{type(obj).__qualname__} holding {type(v).__qualname__}',
                              'a field that is neither a JSON scalar nor a dataclass of them')
        return {'class': cls, 'fields': {f.name: field(getattr(obj, f.name))
                                         for f in dataclasses.fields(obj) if f.init}}


class NodeReader[N: Label, V: Place](Frozen):
    '''A `Reader`: the node bound at `name`, through the place codec.'''

    place_codec : PlaceCodec[V]
    label_codec : LabelCodec[N]
    resolve     : Callable[[str], object]
    name        : N

    def place(self, data: Json) -> V:                   return self.place_codec.read_place(data, self)
    def label(self, data: Json) -> N:                   return self.label_codec.read_label(data, self)
    def places(self, data: list) -> tuple[V, ...]:      return tuple(self.place(p) for p in data)

    def node(self, data: dict) -> NodeDefinition[V]:
        if data['kind'] == IMPLEMENTED:
            node = implemented(self.node(data['node']), self.implementation(data['implementation']))
            first(check_implementation_fits.node(self.name, node))   # a file is refused as it is read
            return node
        if data['kind'] == DRIVEN:
            return self.driven(data)     # a node whose driver does not fit is refused as built
        if (spelling := by_word(Spelling, 'kind').get(data['kind'])) is None:
            raise UnknownKind(self.name, data['kind']).raised
        read = spelling.read(data, self)
        return ConditionalNode(read) if isinstance(read, Condition) else read

    def driven(self, data: dict) -> NodeDefinition[V]:
        '''The roles found by name among those the family names; a name it does not is the
        file disagreeing with its family. Which roles go together is the driver's own rule,
        asked as it is built.'''
        family = self.resolve(data['family'])
        by_name = {r.__qualname__: r for r in family.roles()}
        if any(s['role'] not in by_name for s in data['places']):
            raise Inconsistent(self.name, family.__name__).raised
        return dataclasses.replace(self.node(data['condition']), driver=Driver(
            family, OrderedMap((by_name[s['role']], self.places(s['places'])) for s in data['places'])))

    def attributes(self, entry: list) -> tuple[V, OrderedMap]:
        '''A place and what it carries, each kind found by the `key` its spelling is
        registered under.'''
        place, spelled = self.place(entry[0]), entry[1]
        kinds = {a.key: (kind, a) for kind, a in answered().get(AttributeSpelling, {}).items()}
        if stray := next((k for k in spelled if k not in kinds), None):
            raise UnknownAttribute(place, stray).raised
        return place, OrderedMap((kinds[k][0], kinds[k][1].read(v, self)) for k, v in spelled.items())

    def implementation(self, data: dict) -> object:
        return self.resolve(data['ref']) if 'ref' in data else self.value(data)

    def value(self, data: dict) -> Any:
        cls = self.resolve(data['class'])
        return cls(**{k: self.value(v) if isinstance(v, dict) else v for k, v in data['fields'].items()})


# ---------------------------------------------------------------- names

def reference(obj: object) -> str | None:
    '''`module:qualname` if that finds `obj` again, else `None`: a lambda, a local, anything
    in `__main__` or bound under another name.'''
    module, qualname = getattr(obj, '__module__', None), getattr(obj, '__qualname__', None)
    if not isinstance(module, str) or not isinstance(qualname, str) or module == '__main__':
        return None
    try:
        found = _lookup(module, qualname)
    except (KeyError, AttributeError):
        return None
    return f'{module}:{qualname}' if found is obj else None


def _lookup(module: str, qualname: str) -> object:
    found: object = sys.modules[module]
    for part in qualname.split('.'):
        found = getattr(found, part)
    return found


# ---------------------------------------------------------------- core's own spellings

@answers(FunctionalNode)
class FunctionSpelling(Spelling[FunctionalNode]):
    kind = 'function'

    def write[V: Place](self, node: FunctionalNode[V], w: Writer[Any, V]) -> dict:
        return {'reads': w.places(node.reads), 'owns': w.places(node.owns)}

    def read[V: Place](self, data: dict, r: Reader[Any, V]) -> FunctionalNode[V]:
        return FunctionalNode(r.places(data['reads']), r.places(data['owns']))


