import os

import torch
from pysisyphus.constants import AU2EV, BOHR2ANG

from mace.calculators import MACECalculator
from mace.mace_module import PotentialModule


DEFAULT_MACE_CKPT = (
    "/home/workspace/rlyh/ReactBench/ReactBench/results_fulldata3/checkpoints/"
    "mace-ts1x-fulldata-num16-bz128/"
    "mace.ckpt"
)


def _resolve_ckpt_path(explicit_path=None):
    ckpt_path = explicit_path or os.environ.get("MACE_FINETUNED_CKPT_PATH") or DEFAULT_MACE_CKPT
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"MACE finetuned checkpoint not found: {ckpt_path}. "
            "Set MACE_FINETUNED_CKPT_PATH or pass mace_ckpt_path in config."
        )
    return ckpt_path


def _load_potential(ckpt_path, device):
    module = PotentialModule.load_from_checkpoint(ckpt_path, map_location=device)
    module.eval()
    return module.potential


def get_mace_ckpt_calculator(device="cpu", ckpt_path=None, default_dtype="float32"):
    resolved_ckpt = _resolve_ckpt_path(ckpt_path)
    potential = _load_potential(resolved_ckpt, device=device)
    return MACECalculator(
        models=potential,
        device=device,
        default_dtype=default_dtype,
    )


class MACECKPTMLFF:
    """Lightning checkpoint backed MACE calculator for pysisyphus."""

    def __init__(self, device="cpu", ckpt_path=None, default_dtype="float32"):
        self.device = device
        self.model = get_mace_ckpt_calculator(
            device=device,
            ckpt_path=ckpt_path,
            default_dtype=default_dtype,
        )

    def get_energy(self, molecule):
        molecule.calc = self.model
        energy = molecule.get_potential_energy() / AU2EV
        return {"energy": energy}

    def get_forces(self, molecule):
        molecule.calc = self.model
        energy = molecule.get_potential_energy() / AU2EV
        forces = molecule.get_forces() / AU2EV * BOHR2ANG
        return {
            "energy": energy,
            "forces": forces.flatten(),
        }

    def get_hessian(self, molecule):
        molecule.calc = self.model
        hessian = self.model.get_hessian(atoms=molecule)
        hessian = hessian.reshape(
            molecule.get_number_of_atoms() * 3,
            molecule.get_number_of_atoms() * 3,
        )
        hessian = hessian / AU2EV * BOHR2ANG * BOHR2ANG
        energy = molecule.get_potential_energy() / AU2EV
        return {
            "energy": energy,
            "hessian": hessian,
        }
