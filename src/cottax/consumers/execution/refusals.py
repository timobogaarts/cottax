'''
Why a run is refused: a place a data structure does not index, an implementation it cannot
call, a problem `Drive` cannot give one, a body returning a miscount or failing when traced, a
graph proved below what runs, a node that cannot be a jit cache key, a value given twice or
none.
'''

from ...core import Violation






class ForeignPlace(Violation):
    places    : tuple
    classes   : tuple
    structure : str
    own       : str
    error    = TypeError
    template = ('{places!r}, of classes {classes}: {structure} indexes a {own} alone, so it '
                'neither reads nor writes them')


class NotCallable(Violation):
    node           : object
    implementation : object
    error    = TypeError
    template = ('{node!r} is implemented by {implementation!r}, which describes what runs it '
                'and is not itself something to call -- `Implement` it with a callable here')


class NotADriverImplementation(Violation):
    node           : object
    implementation : object
    error    = TypeError
    template = ('{node!r} is driven, and run by {implementation!r}, which is not a '
                '`DriverImplementation`: nothing says which driver it implements')


class ImplementsAnother(Violation):
    node       : object
    driver     : str
    implements : str
    error    = TypeError
    template = ('{node!r} is driven by {driver}, and its implementation serves {implements}: '
                'what runs it is not the family chosen -- `UnassignDriver` the node and `AssignDriver` another to change it')


class NotSupported(Violation):
    '''A role the driver asks of its family's optional roles that its backend does not serve: a report
    it cannot make, or optional data it would drop without a word.'''
    node           : object
    implementation : str
    roles          : tuple
    error    = TypeError
    template = ('{node!r} asks its driver for {roles!r}, which {implementation} does not '
                'support')


class SupportsWhatIsNotOptional(Violation):
    '''A backend supporting a role its family does not list as optional: never asked for.'''
    implementation : str
    roles          : tuple
    family         : str
    error    = TypeError
    template = '{implementation} supports {roles!r}, which {family} does not list as optional'


class SupportsWithoutNeeds(Violation):
    '''A backend supporting a report but not the data it needs: it could never make it.'''
    implementation : str
    roles          : tuple
    error    = TypeError
    template = ('{implementation} supports reports needing {roles!r}, and not those: support '
                'them too')


class NoneAccepts(Violation):
    node    : object
    problem : object
    error    = ValueError
    template = '{node!r}: no implementation given accepts {problem!r}'


class NoneImplements(Violation):
    node   : object
    family : str
    error    = ValueError
    template = '{node!r}: no implementation given serves its family, {family}'


class NotOptionalAnywhere(Violation):
    op    : str
    roles : tuple
    error    = ValueError
    template = ('{op} asks for {roles!r}, which no problem it drives lists as optional: it would be '
                'placed nowhere')


class ReturnedUnlike(Violation):
    node    : object
    count   : int
    outputs : tuple
    got     : str
    error    = ValueError
    template = ('{node!r} returned {got} for its {count} outputs {outputs!r}: a body returns '
                'one value per output, in order -- one output takes the whole return value')


class AnsweredUnlike(Violation):
    node           : object
    implementation : str
    count          : int
    answered       : tuple
    got            : str
    error    = ValueError
    template = ('{node!r}: {implementation} returned {got} for the {count} it answers, '
                '{answered!r}: a backend returns a tuple, one value per place of '
                '`posed.answered`, in order')


class TraceFailed(Violation):
    node   : object
    reason : str
    error    = TypeError
    template = ('{node!r} fails when traced at these shapes ({reason}): a body jax cannot '
                'trace, or shapes that do not match')


class Unhashable(Violation):
    node   : object
    kind   : str
    count  : int
    leaves : str
    error    = TypeError
    template = ('{node!r}: a {kind} holding {count} unhashable leaf/leaves ({leaves}) cannot '
                'be a jit cache key. A value carried in the graph is an input the graph does '
                'not name -- give it an output on a node of its own, so it can be supplied '
                'without rebuilding')


class BodyByIdentity(Violation):
    node : object
    fn   : object
    error    = TypeError
    template = ('{node!r}: {fn!r} is a bound method, minted fresh on every access and '
                'comparing its receiver by identity, so re-assembling this graph gives a '
                'fresh jit cache key. Pass the object itself if it is callable, or a frozen '
                'dataclass wrapping the call')


class PartialBody(Violation):
    node : object
    fn   : object
    error    = TypeError
    template = ('{node!r}: {fn!r} is a `functools.partial`, which compares by identity, so '
                're-assembling this graph gives a fresh jit cache key. Pass a frozen '
                'dataclass whose fields are the bound arguments')


class NotDriverData(Violation):
    problem : object
    role    : str
    why     : str
    error    = KeyError
    template = ('`values[{role}]` names an unknown of {problem!r}, {why}: only a driven problem\'s '
                'own roles take data')


class NotAnUnknown(Violation):
    role    : str
    written : object
    why     : str
    error    = KeyError
    template = ('`values[{role}]` names {written!r}, {why}: a driver\'s data is keyed by an '
                'unknown of the problem it drives')


class TakesNoValue(Violation):
    problem : object
    role    : str
    place   : object
    error    = ValueError
    template = ('{problem!r}\'s `{role}` is at {place!r}, which a node computes: it takes no '
                'value')


class NotAnInput(Violation):
    places : tuple
    error    = KeyError
    template = ('`values[Inputs]` names {places!r}, which the graph does not read from outside: '
                'only a boundary input takes a value')


class ValuedTwice(Violation):
    place   : object
    sources : tuple
    error    = ValueError
    template = '{place!r} is given twice, by {sources}: an input has one source'


class Unvalued(Violation):
    missing : str
    error    = KeyError
    template = ('no value for {missing} -- by name in `values={{Inputs: {{name: value}}, '
                'Role: {{unknown: value}}}}`, or from a structure in `read_from`')


class NoSlotFor(Violation):
    role : str
    error    = TypeError
    template = ('{role} by structure: a {role} is one per condition, at no unknown\'s place in a '
                'structure -- give or read it by name')


class InsideOnly(Violation):
    place    : object
    encloser : object
    error    = KeyError
    template = ('{place!r} has a value only inside {encloser!r}, another each time that runs its '
                'inside, so the run gives none: read what {encloser!r} owns outside instead')


class NoRoleAt(Violation):
    role    : str
    written : object
    error    = KeyError
    template = ('`out[{role}, {written!r}]`: no driver takes or reports a {role} for the problem '
                'determining it -- a role is read at an unknown of its driven problem')


class NoneTakes(Violation):
    role : str
    error    = KeyError
    template = '{role} by structure: no driver of the graph takes or reports a {role}'


# ---------------------------------------------------------------- the values a run is handed

class InputMissing(Violation):
    places : tuple
    error    = KeyError
    template = 'no value given at {places!r}, which the graph reads and nothing in it computes'


class OwnedGiven(Violation):
    places : tuple
    error    = ValueError
    template = ('a value given at {places!r}, which the graph computes: an owned place only '
                'ever means the value the run computes')


class NotAPlace(Violation):
    places : tuple
    error    = KeyError
    template = 'a value given at {places!r}, which the graph neither reads nor computes'


__all__ = [
    'InputMissing', 'NotAPlace', 'OwnedGiven',
    'ForeignPlace', 'NotCallable', 'NotADriverImplementation',
    'ImplementsAnother', 'NotSupported', 'SupportsWhatIsNotOptional', 'SupportsWithoutNeeds', 'NoneAccepts', 'NoneImplements',
    'NotOptionalAnywhere',
    'ReturnedUnlike', 'AnsweredUnlike', 'TraceFailed', 'Unhashable',
    'BodyByIdentity', 'PartialBody',
    'NotDriverData', 'NotAnUnknown', 'TakesNoValue', 'NotAnInput', 'ValuedTwice', 'Unvalued', 'NoSlotFor', 'InsideOnly', 'NoRoleAt',
    'NoneTakes',
]
