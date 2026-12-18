'''A tree of models declared: walked in written order, the values and facts written beside it
on the graph, as the base of a plan (`declare`).'''

from collections.abc import Callable, Iterator, Mapping
import dataclasses
from typing import Any

from ...core import (
    Condition, ConditionalNode, Label, NodeDefinition, Place, Violation,
    Graph, Plan, Valid,
)
from ...core.frozen import OrderedMap, answer, answers, checked
from ...core.valued import Value
from ..surface.interface import DerivedNames, Written
from ..surface.interface_types import Field, Index, Key, Step
from .interface_types import Declaration, Fact, NamedWhenBound, Wrapper, merged_facts, unwrapped
from .refusals import HeldNotInModel, Nameless, Unnamed, ValuesDiffer


type Steps = tuple[Step, ...]

# ---------------------------------------------------------------- a tree of models walked

def _check_held_in_model(*models: Any) -> Iterator[Violation]:
    '''A declaration another holds is a leaf too: what stays when held is bound at its name.'''
    found = [leaf for _, leaf, _ in _leaves(*models)]
    in_model = {id(leaf) for leaf in found}
    if missing := tuple(repr(c) for leaf in found if isinstance(leaf, Declaration)
                        for c in leaf.holds
                        if isinstance(c, Declaration) and id(c) not in in_model):
        yield HeldNotInModel(missing)


@checked(_check_held_in_model)
def declare(*models: Any) -> Plan:
    '''Everything the models declare, each at the node name its position in the tree gives,
    as the base graph of a plan, carrying what is written beside it: a `Value` at each place
    a value is written for, each `Fact` on its place, or on the node its model binds.
    `declare(d1, d2, {'opt': opt})`. A declaration held by another keeps only
    `nodes_when_held`, a held node nothing.'''
    found = _leaves(*models)
    held = {id(c) for _, leaf, _ in found if isinstance(leaf, Declaration) for c in leaf.holds}
    places = (p for _, leaf, _ in found for p in (
        leaf.outputs if isinstance(leaf, Declaration) else (*leaf.owns, *leaf.reads)))
    if (first := next(places, None)) is None:
        if found:
            raise Nameless(tuple(leaf for _, leaf, _ in found)).raised
        return Plan(Graph({}, {}))
    names = answer(DerivedNames, first)
    nodes, node_facts, bound = [], [], []
    for steps, leaf, facts in found:
        at = names.node_in_tree(steps) if steps is not None else loose_at(leaf, names)
        if isinstance(leaf, Declaration):
            renaming = leaf.renaming(at) if isinstance(leaf, NamedWhenBound) else {}
            nodes.extend((n, d.relabel(renaming) if renaming else d) for n, d in
                         (leaf.nodes_when_held(at) if id(leaf) in held else leaf.nodes(at)))
            bound.append((leaf, renaming))
        elif id(leaf) not in held:
            nodes.append((at, ConditionalNode(leaf) if isinstance(leaf, Condition) else leaf))
        node_facts.append((at, facts))
    definitions = OrderedMap(nodes)
    if facts := merged_facts(node_facts):
        if unbound := tuple(at for at in facts if at not in definitions):
            raise TypeError(f'facts are written around models binding no node at {unbound!r}: '
                            f'a fact around a model goes on the node its slot binds')
        definitions = OrderedMap((n, dataclasses.replace(d, attributes=d.attributes | facts[n])
                                     if n in facts else d) for n, d in definitions.items())
    graph = Graph(definitions, places=_entries(bound))
    Valid.prove(graph)                    # a declared model is well formed, or refused here
    return Plan(graph)


def _entries[V: Place](bound: list[tuple[Declaration, Mapping[V, V]]]
                       ) -> OrderedMap[V, OrderedMap]:
    '''What each place carries, each declaration's places renamed as it was bound: the value
    written for it, then its facts. Two declarations giving one place different values, or
    different facts of a kind, are refused.'''
    values: dict[V, Any] = {}
    for leaf, renaming in bound:
        for p, v in leaf.given.items():
            p = renaming.get(p, p)
            if p in values and not _same(values[p], v):
                raise ValuesDiffer(p).raised
            values[p] = v
    facts = merged_facts((renaming.get(p, p), tuple(kinds.values()))
                         for leaf, renaming in bound for p, kinds in leaf.facts.items())
    return OrderedMap((p, OrderedMap({**({Value: values[p]} if p in values else {}),
                                      **facts.get(p, {})}))
                      for p in dict.fromkeys((*values, *facts)))


def _same(a: Any, b: Any) -> bool:
    '''One value written twice: the same object, or equal plain values.'''
    if a is b:
        return True
    try:
        return bool(a == b)
    except (TypeError, ValueError):                 # an array: only the same object is the same
        return False


# --------------------------------------------- internal helpers

def _leaves(*models: Any
           ) -> list[tuple[Steps | None, Declaration | NodeDefinition, tuple[Fact, ...]]]:
    '''Every declaration and node the models hold, with the steps to it (`None` for one
    handed over loose) and the facts written around it: each of their top-level entries
    (`_join`) walked under its step. Anything else in a slot is refused.'''
    found = [(None if step is None else (step, *steps), leaf) for step, child in _join(*models)
             for steps, leaf in _walk(child, _is_model)]
    if strays := [leaf for _, leaf in found if not _is_model(leaf)]:
        raise TypeError(f'{strays[0]!r} is not a model: a slot holds a wrapper, a node '
                        f'definition, None or a tree of those -- a setting is a place, read '
                        f'like any other')
    return [(steps, *unwrapped(leaf)) for steps, leaf in found]


def _walk(tree: Any, is_leaf: Callable[[Any], bool]) -> list[tuple[Steps, Any]]:
    '''Every leaf with its steps, a leaf being what `is_leaf` says or anything that is no
    container, and `None` holding nothing: a mapping's keys in the order written, a dataclass
    by its public fields.'''
    out = []
    def down(x: Any, steps: Steps) -> None:
        children = None if is_leaf(x) else _children(x, is_leaf)
        if children is None:
            out.append((steps, x))
        for step, child in children or ():
            down(child, (*steps, step))
    down(tree, ())
    return out


def _join(*models: Any) -> list[tuple[Step | None, Any]]:
    '''The top-level entries of several models, side by side: a model handed over loose
    under `None`, named by itself (`Declaration.loose_at`), and every other tree's own
    entries. `_join(disc1, {'opt': opt})` is `[(None, disc1), (Key('opt'), opt)]`.'''
    entries = []
    for model in models:
        if _is_model(model):
            entries.append((None, model))
        elif (children := _children(model, _is_model)) is None:
            raise TypeError(f'{model!r} is not a model: a wrapper, or a tree of models')
        else:
            entries.extend(children)
    return entries


def _children(x: Any, is_leaf: Callable[[Any], bool]) -> list[tuple[Step, Any]] | None:
    '''What a container holds, one step deeper, in written order; `None` for no container.'''
    if x is None:
        return []
    if isinstance(x, Mapping):
        return [(Key(k), v) for k, v in x.items()]
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        children = []
        for f in dataclasses.fields(x):
            value = getattr(x, f.name)
            if f.init and not f.name.startswith('_'):
                children.append((Field(f.name), value))
            elif any(is_leaf(leaf) for _, leaf in _walk(value, is_leaf)):
                raise TypeError(f'{type(x).__name__}.{f.name} holds a model but is no slot '
                                f'(private, or not in `__init__`): make it a public field')
        return children
    if isinstance(x, tuple) and hasattr(x, '_fields'):
        return [(Field(f), getattr(x, f)) for f in x._fields]
    if isinstance(x, (tuple, list)):
        return [(Index(i), v) for i, v in enumerate(x)]
    return None


def _is_model(x: Any) -> bool:
    '''A declaration, a node or a condition (declared as the node holding it), with facts or
    not.'''
    return isinstance(unwrapped(x)[0], (Declaration, NodeDefinition, Condition))




def loose_at[N](model: Declaration | NodeDefinition, names: DerivedNames[N, Any]) -> N:
    '''The node name a model handed over loose takes, refused where it says none.'''
    at = model.loose_at(names) if isinstance(model, Declaration) else None
    if at is None:
        raise Unnamed(repr(model)).raised
    return at


class WrittenDeclaration(Written):
    '''A declaration written where a name is due: as a node name, the one it takes handed over
    loose (`loose_at`, refused where it says none).'''

    def node(self, written: Declaration, names: DerivedNames) -> Any:
        return loose_at(written, names)


@answers(Wrapper)
class WrittenWrapper(WrittenDeclaration):
    '''A wrapper stands for its outputs.'''

    def places(self, written: Wrapper) -> tuple[Any, ...]:
        return written.outputs


@answers(Declaration)
class WrittenProblem(WrittenDeclaration):
    '''Any other declaration, a problem, stands for no place.'''

    def places(self, written: Declaration) -> None:
        return None


__all__ = ['declare', 'loose_at']
