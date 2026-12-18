r'''
Running a realised graph in plain Python.

Dependency:

interface_types                  (what a driver's implementation is handed (Posed) and tries
 ||                               values through (ConditionMap))
 \/
interface      refusals          (interface: what a feature registers, of a place, the
 ||             ||                DataStructure for its class; what a study chooses, what
 \/             ||                runs a driver (DriverImplementation);
walk <----------'                 refusals: every refusal kind)
 ||                              (walk: Runnable over realisation.Realised, every
 ||                               implementation callable, a driver's one of it; walk, the
 ||                               loop over the steps with an Env and an Enclosed handed to an
 ||                               AtEnclosed; InteriorConditionMap, a problem posed by its
 ||                               interior. No library's: the same under any engine)
 \/
values                           (GraphWithValues, a graph and a value at each input; run,
 ||                               the walk of one, proving the graph a Runnable)
 ||
 ||==> engines/                  (what one library needs of a graph it runs. jax: Jittable,
 ||                               every node a jit cache key; Traced, the run traced once: the
 ||                               graph's jaxpr, every place's shape)
 \/
structures                       (Inputs, the key of a variable's own value; slots, each place
 ||                               a run takes a value at and what the caller calls it;
 ||                               read_from, each read where a caller's structure holds it;
 ||                               unasked, what a structure holds that none reads; unvalued,
 ||                               valued_once, one value per input; Assessed, that lookup kept
 ||                               for asking; write_back, write_role; Results, a run's values
 ||                               asked for by name)
 \/
drive                            (Drive: every undriven problem driven and implemented by the
 ||                               first implementation accepting it, its data and reports at
 ||                               the places a rule it is handed gives)
 \/
part <-- surface.interface       (part: names read, and the above called on them, as a surface's
                                  methods: Driving, `drive`; Running, a model valued and run by
                                  name or from a caller's structures)

Imported by name, not here: `engines.jax`; `walk`'s `blamed`;
`part`, what a surface joins: running a graph needs no surface.

'''

from .values import GraphWithValues, run
from .walk import Runnable
from .structures import Assessed, Inputs, Results, read_from, slots, unasked, unvalued, valued_once, write_back, write_role
from .drive import Drive

__all__ = ['GraphWithValues', 'Runnable', 'run', 'Inputs', 'read_from', 'slots', 'unasked', 'unvalued', 'valued_once', 'write_back', 'write_role', 'Drive',
           'Results', 'Assessed']
