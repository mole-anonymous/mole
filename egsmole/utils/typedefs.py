
from typing import Tuple, List, Dict, Any, Union
#TODO: consider removing the next two imports since it may slow things down
import torch
from pyscf import gto

Atom = Tuple[str, List[float]]
Molecule = List[Atom]

OOVV = torch.Tensor  # Shape: (n_occ, n_occ, n_vir, n_vir)
OV = torch.Tensor    # Shape: (n_occ, n_vir)
OVOV = torch.Tensor  # Shape: (n_occ, n_vir, n_occ, n_vir)
C_MAT = torch.Tensor # Shape: (n_basis, n_basis)
MOL = gto.Mole

