r'''
A switch as a condition node: several ways to compute a place, the one a selector names run.

Dependency:

mints                            (Arm: what is handed to the arms is named for)
switch_condition                 (Handed, Chosen; SwitchCondition, the selector, what the arms
 ||                               are handed and what is chosen; is_switch)
 ||----------------
 \/               \/
contracts        rewrites        (contracts: Switching, the driver family;
                                  rewrites: AddSwitch, a switch put after the nodes of its arms)

Imported by name, not here: `contracts`, and what the language tells each consumer
(`consumers/`).

'''

from .mints import Arm
from .rewrites import AddSwitch
from .switch_condition import Chosen, Handed, SwitchCondition, is_switch

__all__ = ['Handed', 'Chosen', 'SwitchCondition', 'is_switch', 'Arm', 'AddSwitch']
