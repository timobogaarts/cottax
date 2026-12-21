'''
`Frozen`, the base every frozen dataclass of the graph layer inherits from: `AbstractVar`
and `AbstractClassVar` as in equinox, without jax; abstract-or-final enforced for them and
for every method; `checks` (per value) and `class_checks` (per concrete class) accumulated
per level rather than overridden; `converted` fields, which take more than they hold;
`Marker`, a class named and never built.
'''

import inspect
from abc import ABC
from dataclasses import MISSING, dataclass, field, fields
from collections.abc import Callable, Hashable, Iterator
import functools
from functools import cached_property
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, get_origin

if TYPE_CHECKING:
    type AbstractVar[T] = Annotated[T, 'AbstractVar']
    from typing import ClassVar as AbstractClassVar
    from typing import ClassVar as PerLevel
else:
    class AbstractVar[T]:
        '''Annotation only, on a level: `fn: AbstractVar[Callable]`.'''

    class AbstractClassVar[T]:
        '''Annotation only, on a level: `fn: AbstractClassVar[Callable]`. A class variable'''

    class PerLevel[T]:
        '''Annotation only, on the level that declares it: `checks: PerLevel[tuple] = ()`.
        A class variable each level binds for itself, read with `per_level`, which
        accumulates them root first -- so a level adds and never replaces.'''


class _Unbound:
    '''What the level binds in place of the annotation: abstract to ABC until a subclass
    binds the name, and absent on a class that declares it as a field.'''

    __isabstractmethod__ = True

    def __init__(self, name: str, level: type) -> None:
        self.name, self.level = name, level

    def __get__(self, obj, owner=None):
        for cls in owner.__mro__:
            if cls is self.level:
                break
            annotation = inspect.get_annotations(cls).get(self.name)
            if annotation is not None and not _is_class_var(annotation):
                raise AttributeError(f'{owner.__name__}.{self.name} is a field, set per instance')
        return self

    def __repr__(self) -> str:
        return f'<AbstractVar {self.level.__name__}.{self.name}>'


def _is_class_var(annotation) -> bool:
    return (annotation is ClassVar or get_origin(annotation) is ClassVar
            or (isinstance(annotation, str) and annotation.startswith('ClassVar')))


def _abstract_kind(annotation) -> 'type | None':
    '''`AbstractVar`, `AbstractClassVar`, or `None` for an ordinary annotation. A marker
    written as a string (`from __future__ import annotations`) is refused, not taken for a
    field; any other string (a forward reference) is an ordinary annotation.'''
    if isinstance(annotation, str):
        if annotation.startswith(('AbstractVar', 'AbstractClassVar', 'PerLevel')):
            raise NotImplementedError(f'a stringified `{annotation.split("[")[0]}` annotation '
                                      f'is not supported')
        return None
    if annotation in (AbstractVar, AbstractClassVar):
        raise TypeError(f'`{annotation.__name__}` must be subscripted with the type a final binds')
    origin = get_origin(annotation)
    return origin if origin in (AbstractVar, AbstractClassVar) else None


def converted(convert: Callable[[Any], Any], *, default: Any = MISSING, **options: Any) -> Any:
    '''A field whose value is passed through `convert` at construction, before any check: the
    class says what it takes beside what it holds (`= converted(as_ordered_map)` takes a dict
    too). `convert` gives back a value it already converted unchanged, since a copy or a
    `dataclasses.replace` builds again from the fields. A default is converted once, here;
    `options` are `dataclasses.field`'s.'''
    if default is not MISSING:
        options['default'] = convert(default)
    return field(metadata={'convert': convert}, **options)


class Frozen(ABC):
    '''
    Every subclass is a frozen dataclass whose `checks`, each level's added to its
    ancestors', run at post-init.
    '''

    checks : PerLevel[tuple[Callable[[Any], object], ...]] = ()
    '''
    Callable [self] -> iterable of violations, raised at construction. A level's checks are
    asked only once every level above it holds, as a rule group's are; siblings in one level
    do not assume each other.
    '''

    class_checks : PerLevel[tuple[Callable[[type], object], ...]] = ()
    '''
    Callable [cls] -> iterable of violations, raised when a concrete class (nothing left
    abstract) is made, each subclass again; asked level by level as `checks` are.
    '''

    __per_level__ = frozenset({'checks', 'class_checks'})
    '''The names declared `PerLevel` here and above: what `per_level` may be asked.'''

    __converted__ : ClassVar[tuple[tuple[str, Callable[[Any], Any]], ...]] = ()
    '''Each `converted` field of the class, with its converter: set once per class.'''

    @classmethod
    def per_level(cls, name: str) -> 'Iterator[Callable]':
        '''
        Get the attribute `name` from each level in the MRO, in order from base to
        implementation. `name` is one a level declared `PerLevel`.
        '''
        if name not in cls.__per_level__:
            raise TypeError(f'{cls.__name__}.{name} is not declared `PerLevel`, so no level '
                            f'accumulates it')
        for level in reversed(cls.__mro__):
            yield from level.__dict__.get(name, ())

    def __post_init__(self) -> None:
        '''
        Convert each `converted` field, then ask each level's checks, root first. At the first
        level refusing anything, raise its first violation, carrying all of that level's as
        `violations` and this value as `refused`; the levels below are not asked.
        '''
        for name, convert in type(self).__converted__:
            object.__setattr__(self, name, convert(getattr(self, name)))
        _refuse(type(self), 'checks', self)

    def __reduce__(self) -> tuple:
        '''Rebuilt through the constructor from the fields alone, so a pickle or a copy is
        checked like any other value and comes back cold: a cached answer in `__dict__` is
        a memo, not the value -- the same rule the cache follows for equality and the jit
        key.'''
        return _rebuilt, (type(self), {f.name: getattr(self, f.name) for f in fields(self) if f.init})

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)

        for name in ('__post_init__', '__init__'):
            if name in cls.__dict__:
                raise TypeError(
                    f'{cls.__name__} defines `{name}`, which would bypass `Frozen`\'s '
                    f'runner: declare `checks = (...)` instead, and build any other way '
                    f'through a classmethod ending in `cls(...)`'
                )

        # As equinox's `better_dataclass` does it: read through `inspect.get_annotations`
        # and *assign* the filtered dict back, since Python 3.14 (PEP 649) evaluates class
        # annotations lazily and keeps nothing in the class `__dict__` to edit in place.
        annotations = inspect.get_annotations(cls)
        per_level = {n for n, a in annotations.items() if get_origin(a) is PerLevel}
        cls.__per_level__ = frozenset(per_level).union(
            *(getattr(k, '__per_level__', ()) for k in cls.__mro__[1:]))
        kinds = {n: k for n, a in annotations.items() if (k := _abstract_kind(a)) is not None}
        for name in kinds:
            if name in cls.__dict__:
                raise TypeError(f'{cls.__name__}.{name} is abstract and cannot have a value')
            setattr(cls, name, _Unbound(name, cls))
        cls.__annotations__ = {n: a for n, a in annotations.items()
                               if n not in kinds and n not in per_level}

        # `dataclass` writes a `__hash__` on every class without one in its own body, so
        # a hash a level wrote would be shadowed on each final. Carry it down instead: required
        # for properly writing custom jax-allowable hashes.
        # An `__eq__` a level wrote is carried down too, and comes with a `__hash__` written
        # beside it: equal values hash equal, which a generated hash over the fields would not
        # promise against a written equality.
        if '__eq__' in cls.__dict__:
            if cls.__dict__.get('__hash__') is None:
                raise TypeError(f'{cls.__name__} writes `__eq__` without a `__hash__` beside it: '
                                f'equal values must hash equal, so write both on one level')
            cls.__written_eq__ = True
        if '__hash__' in cls.__dict__:
            cls.__written_hash__ = cls.__dict__['__hash__']
        elif (written := getattr(cls, '__written_hash__', None)) is not None:
            cls.__hash__ = written
        # A `__repr__` a level wrote is carried down the same way, marked as the hash is: the
        # one `dataclass` generated on a level above is in its `__dict__` too, and over that
        # level's fields only, so it is never carried.
        if '__repr__' in cls.__dict__:
            cls.__written_repr__ = True
        dataclass(frozen=True, eq=not getattr(cls, '__written_eq__', False),
                  repr=not getattr(cls, '__written_repr__', False))(cls)
        cls.__converted__ = tuple((f.name, f.metadata['convert']) for f in fields(cls)
                                  if f.init and 'convert' in f.metadata)
        # The hash `dataclass` generated, over the eq fields, computed once per instance:
        # a value is frozen, so the memo can never be stale, and it lives in `__dict__`
        # like every cached query. A hash a level wrote is left as it is.
        if getattr(cls, '__written_hash__', None) is None and '__hash__' in cls.__dict__:
            cls.__field_hash__ = cls.__dict__['__hash__']
            cls.__hash__ = _cached_hash

        cls.__annotations__ = annotations           # restored for readers; no longer a field
        per_class = {n for k in cls.__mro__[1:] for n in getattr(k, '__abstract_class_vars__', ())}
        per_class |= {n for n, k in kinds.items() if k is AbstractClassVar}
        cls.__abstract_class_vars__ = frozenset(per_class)
        if as_field := [n for n in per_class if n in {f.name for f in fields(cls)}]:
            raise TypeError(
                f'{cls.__name__} binds {", ".join(sorted(as_field))} as a field, but an '
                f'`AbstractClassVar` is per class: bind it as a class attribute'
            )
        _refuse_overrides(cls)
        _refuse_joined_twice(cls)
        # Abstract or final: bound once in a line of descent, never rebound below it.
        if rebound := [n for n in per_class if n in cls.__dict__ and any(
                n in k.__dict__ and not isinstance(k.__dict__[n], _Unbound) for k in cls.__mro__[1:])]:
            raise TypeError(
                f'{cls.__name__} rebinds {", ".join(sorted(rebound))}, which a level above it '
                f'already bound: an `AbstractClassVar` is bound once, by a final'
            )
        if not inspect.isabstract(cls):       # `dataclass` brought its abstract methods up to date
            _refuse(cls, 'class_checks', cls)


def _refuse(cls: type, name: str, subject: Any) -> None:
    '''Ask each level's `name` checks of `subject`, root first. At the first level refusing
    anything, raise its first violation, carrying all of that level's as `violations` and
    `subject` as `refused`; the levels below are not asked.'''
    for level in reversed(cls.__mro__):
        found = [v for check in level.__dict__.get(name, ()) for v in check(subject)]
        if found:
            exception = found[0].raised
            exception.violations, exception.refused = tuple(found), subject
            raise exception


def _rebuilt(cls: type, state: dict) -> Any:
    '''What a pickle or a copy of a `Frozen` calls: `cls(**state)`, checks and all.'''
    return cls(**state)


def _cached_hash(self) -> int:
    '''`__field_hash__` once, then the memo; nothing is memoised when hashing raises.'''
    memo = self.__dict__
    try:
        return memo['_frozen_hash']
    except KeyError:
        memo['_frozen_hash'] = value = self.__field_hash__()
        return value

class remembered[T]:
    '''
    A cached property for a function defined off the class: `fn(value, *key)`, remembered
    on `value` itself (its `__dict__`, so it lives and dies with the value; a copy or a
    pickle starts empty). The answer must depend on `value` and `key` alone (a pure
    function).
    '''

    def __init__(self, fn: Callable[..., T]) -> None:
        self.fn = fn
        functools.update_wrapper(self, fn)

    def __call__(self, value: Any, *key: Hashable) -> T:
        memo = value.__dict__.setdefault('_remembered', {})
        try:
            return memo[(self, *key)]
        except KeyError:
            memo[(self, *key)] = answer = self.fn(value, *key)
            return answer


def _implementation(value: object) -> 'Callable | None':
    '''The function behind a method, property, cached property, static or class method, or
    what a descriptor names as its `__implementation__`; `None` for anything else -- a plain
    value, which accumulates or is bound once.'''
    if isinstance(value, type):
        return None
    if (implementation := getattr(value, '__implementation__', None)) is not None:
        return implementation
    if isinstance(value, (staticmethod, classmethod)):
        return value.__func__
    if isinstance(value, property):
        return value.fget
    if isinstance(value, cached_property):
        return value.func
    return value if inspect.isfunction(value) else None


def _refuse_overrides(cls: type) -> None:
    '''Abstract or final, for methods: a class may implement a name only where no level
    above it already did -- binding an abstract one is what a final is for. Dunders are
    exempt: they are Python's protocols, cooperative or written by `dataclass`.'''
    for name, value in cls.__dict__.items():
        if name.startswith('__') and name.endswith('__') or (f := _implementation(value)) is None:
            continue
        for level in cls.__mro__[1:]:
            if name not in level.__dict__:
                continue
            above = level.__dict__[name]
            g = _implementation(above)
            if g is None or g is f or getattr(g, '__isabstractmethod__', False):
                break                          # a value, the same one, or abstract: fine
            raise TypeError(
                f'{cls.__name__}.{name} overrides the one {level.__name__} implements: a '
                f'level implements a name once. Subclass the level that leaves `{name}` '
                f'abstract, or make it abstract on {level.__name__} with finals beside '
                f'{cls.__name__}'
            )


def _refuse_joined_twice(cls: type) -> None:
    '''Abstract or final, across a join: two levels of `cls`, neither above the other, may
    not implement one name with different functions, which the order of the bases would
    otherwise settle silently. Dunders and abstract methods are exempt, as for an override.'''
    found: dict[str, tuple[type, Callable]] = {}
    for level in cls.__mro__:
        for name, value in level.__dict__.items():
            if (name.startswith('__') and name.endswith('__')
                    or (f := _implementation(value)) is None
                    or getattr(f, '__isabstractmethod__', False)):
                continue
            first, g = found.setdefault(name, (level, f))
            if g is not f and not issubclass(first, level):
                raise TypeError(
                    f'{cls.__name__} joins {first.__name__} and {level.__name__}, which both '
                    f'implement `{name}`: a level implements a name once. Make it abstract on '
                    f'a level both share, or implement it on one of them only'
                )


class Marker(Frozen):
    '''Named by its class and never built, compared by identity: a relation's kind, a role,
    a driver family. Its class variables say what it is; it has no fields.'''

    def __new__(cls, *args: Any, **kwargs: Any) -> 'Marker':
        raise TypeError(f'{cls.__name__} is a marker, not a value: name the class, never build it')
