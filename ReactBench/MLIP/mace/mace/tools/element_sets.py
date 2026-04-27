from __future__ import annotations

from typing import List

from ase.data import atomic_numbers
from mace.tools.utils import AtomicNumberTable


SWAP_TMC_UNION_ELEMENTS: List[str] = [
    "H", "B", "C", "N", "O", "F",
    "Si", "P", "S", "Cl",
    "Ge", "As", "Se", "Br",
    "Ti", "Zn",
    "Ag", "Ru", "Rh", "Pd", "I",
    "Os", "Ir", "Pt", "Au",
]

SWAP_TMC_UNION_ATOMIC_NUMBERS: List[int] = [
    atomic_numbers[symbol] for symbol in SWAP_TMC_UNION_ELEMENTS
]


def get_swap_tmc_union_elements() -> List[str]:
    return list(SWAP_TMC_UNION_ELEMENTS)

def get_swap_tmc_union_atomic_numbers() -> List[int]:
    return list(SWAP_TMC_UNION_ATOMIC_NUMBERS)


def get_swap_tmc_union_z_table() -> AtomicNumberTable:
    return AtomicNumberTable(get_swap_tmc_union_atomic_numbers())