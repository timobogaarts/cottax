r'''
A design of experiments as a condition node: a model run once per sample, its outputs collected.

Dependency:

mints                            (Samples, Sampled: what the tables are named for)
doe_condition                    (Swept, Collected; DoeCondition, the places swept and collected,
 ||                               each with its table; is_doe)
 ||----------------
 \/               \/
contracts        rewrites        (contracts: Sampling, the driver family;
                                  rewrites: AddDoE, a DoE put around part of a graph)

Imported by name, not here: `contracts`, and what the language tells each consumer
(`consumers/`).

'''

from .doe_condition import Collected, DoeCondition, Swept, is_doe
from .mints import Sampled, Samples
from .rewrites import AddDoE

__all__ = ['Swept', 'Collected', 'DoeCondition', 'is_doe', 'Samples', 'Sampled', 'AddDoE']
