'''
What a graph answers to before anything runs it: every node carrying what runs it, over
`driven.Driven`. It does not ask whether a backend *can* run what it finds -- that is
the backend's proof, a level under this.
'''

from collections.abc import Iterator

from ...core import Label, NodeDefinition, Place, Rules, Violation, per_node_check
from ..conditional import Driven
from .implemented import check_implementation_fits, is_implemented


@per_node_check
def check_implemented[N: Label, V: Place](name: N, node: NodeDefinition[V]) -> Iterator[Violation]:
    '''Every node carries what runs it -- a function its body, a problem its driver's
    implementation. An executable graph holds no bare condition, so that is every node.'''
    if not is_implemented(node):
        yield NoImplementation(name)


class ImplementedNodes(Rules):
    '''Every node carries what runs it, where it fits. The implemented layer's two node rules;
    `Implement` asks the second before the graph is touched.'''
    rules = (check_implemented, check_implementation_fits)


class Implemented(Driven, ImplementedNodes):
    '''A driven graph with what runs every node: what a backend's proof strengthens.'''


# ----------------------------------------------------------------- violation finals

class NoImplementation(Violation):
    node : object
    error    = ValueError
    template = ('{node!r} carries nothing that runs it -- `Implement` it. Drawing, rewriting, '
                'proving and exporting a graph holding one is fine; only running it is not')
