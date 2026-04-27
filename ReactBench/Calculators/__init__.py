"""
ReactBench Calculators Package
Provides MLFF calculators for both run_pygsm.py and pysisyphus interfaces
"""

# Factory functions for calculators
# LeftNet
def create_leftnet_calculator(device="cpu"):
    """Create LeftNet calculator for run_pygsm.py"""
    from .leftnet import get_leftnet_calculator
    return get_leftnet_calculator(device=device, use_autograd=True)

def create_leftnet_mlff(device="cpu"):
    """Create LeftNet MLFF for pysisyphus"""
    from .leftnet import LeftNetMLFF
    return LeftNetMLFF(device=device, use_autograd=True)


# LeftNet with direct forces
def create_leftnet_calculator_d(device="cpu"):
    """Create LeftNet calculator for run_pygsm.py with direct forces"""
    from .leftnet import get_leftnet_calculator
    return get_leftnet_calculator(device=device, use_autograd=False)

def create_leftnet_mlff_d(device="cpu"):
    """Create LeftNet MLFF for pysisyphus with direct forces"""
    from .leftnet import LeftNetMLFF
    return LeftNetMLFF(device=device, use_autograd=False)

# MACE-pretrained
def create_mace_pretrained_calculator(device="cpu"):
    """Create MACE calculator for run_pygsm.py"""
    from .mace import get_mace_calculator
    return get_mace_calculator(device=device, ver='pretrain')

def create_mace_pretrained_mlff(device="cpu"):
    """Create MACE MLFF for pysisyphus"""
    from .mace import MACEMLFF
    return MACEMLFF(device=device, ver='pretrain')

# MACE-finetuned
def create_mace_finetuned_calculator(device="cpu"):
    """Create MACE calculator for run_pygsm.py"""
    from .mace import get_mace_calculator
    return get_mace_calculator(device=device, ver='finetuned')

def create_mace_finetuned_mlff(device="cpu"):
    """Create MACE MLFF for pysisyphus"""
    from .mace import MACEMLFF
    return MACEMLFF(device=device, ver='finetuned')


# MACE-finetuned Lightning checkpoint
def create_mace_finetuned_ckpt_calculator(device="cpu"):
    """Create checkpoint-backed MACE calculator for run_pygsm.py"""
    from .mace_ckpt import get_mace_ckpt_calculator
    return get_mace_ckpt_calculator(device=device)


def create_mace_finetuned_ckpt_mlff(device="cpu"):
    """Create checkpoint-backed MACE MLFF for pysisyphus"""
    from .mace_ckpt import MACECKPTMLFF
    return MACECKPTMLFF(device=device)


# Unified mapping: calculator name -> factory functions
CALCULATOR_FACTORIES = {
    'leftnet': {
        'calculator': create_leftnet_calculator,
        'mlff': create_leftnet_mlff,
    },
    'leftnet-d': {
        'calculator': create_leftnet_calculator_d,
        'mlff': create_leftnet_mlff_d,
    },
    'mace-pretrain': {
        'calculator': create_mace_pretrained_calculator,
        'mlff': create_mace_pretrained_mlff,
    },
    'mace-finetuned': {
        'calculator': create_mace_finetuned_calculator,
        'mlff': create_mace_finetuned_mlff,
    },
    'mace-finetuned-ckpt': {
        'calculator': create_mace_finetuned_ckpt_calculator,
        'mlff': create_mace_finetuned_ckpt_mlff,
    },
}

# Available calculator names
AVAILABLE_CALCULATORS = list(CALCULATOR_FACTORIES.keys())

def get_calculator(calc_name, device="cpu"):
    """
    Get calculator instance by name (for run_pygsm.py)
    
    Parameters
    ----------
    calc_name : str
        Name of the calculator (e.g., 'leftnet', 'leftnet-d')
    device : str
        Device to run calculations on ('cpu' or 'cuda')
    
    Returns
    -------
    LeftNetCalculator instance
    """
    if calc_name not in CALCULATOR_FACTORIES:
        raise ValueError(f"Unknown calculator: {calc_name}. Available: {AVAILABLE_CALCULATORS}")
    
    return CALCULATOR_FACTORIES[calc_name]['calculator'](device=device)

def get_mlff(calc_name, device="cpu"):
    """
    Get MLFF instance by name (for pysisyphus)
    
    Parameters
    ----------
    calc_name : str
        Name of the calculator (e.g., 'leftnet', 'leftnet-d')
    device : str
        Device to run calculations on ('cpu' or 'cuda')
    
    Returns
    -------
    LeftNetMLFF instance
    """
    if calc_name not in CALCULATOR_FACTORIES:
        raise ValueError(f"Unknown MLFF: {calc_name}. Available: {AVAILABLE_CALCULATORS}")
    
    return CALCULATOR_FACTORIES[calc_name]['mlff'](device=device)

__all__ = [
    # Utilities
    'CALCULATOR_FACTORIES', 'AVAILABLE_CALCULATORS',
    'get_calculator', 'get_mlff'
] 
