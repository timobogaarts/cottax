'''
The value layer every class stands on: `Frozen`, the frozen dataclass base with its
abstract variables, its checks and `remembered`, a `cached_property` written outside the class (`base.py`), `OrderedMap`, the mapping a value
stores (`ordered_map.py`), `Violation`, what a check yields and
how a refusal is raised or collected, `checked`, a function declaring its checks as a class
does, `name_of` and `dotted`, a callable or a class named in a message (`violation.py`), and how a feature's class gets into a consumer: an `Answer`
registered with `answers` and found by `answer`, or a `Choice`, its finals marked `choice` and listed by `choices`
(`answer.py`).
'''

from .base import AbstractClassVar, AbstractVar, Frozen, Marker, PerLevel, converted, remembered
from .ordered_map import OrderedMap, as_ordered_map
from .answer import Answer, Choice, Pair, answer, answer_for_class, answer_for_pair, answered, answers, choice, choices
from .violation import Violation, checked, dotted, first, name_of, violations

__all__ = [
    'AbstractClassVar', 'AbstractVar', 'Frozen', 'Marker', 'PerLevel', 'converted', 'remembered', 'OrderedMap',
    'as_ordered_map',
    'Answer', 'Choice', 'Pair', 'answer', 'answer_for_class', 'answer_for_pair', 'answered', 'answers', 'choice', 'choices',
    'Violation', 'checked', 'first', 'violations', 'name_of', 'dotted',
]
