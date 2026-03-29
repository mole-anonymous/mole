import e3nn
import einops
import torch

try:
    import cuequivariance_torch as cuet
    import cuequivariance as cue
except ImportError:
    cuet = None
    print("Warning: Cuequivariance is not available.")

from egsmole.utils.irrep_utils import convert_layout


class Identity(torch.nn.Module):
    def __init__(
        self,
        irreps_input,
        irreps_hidden=None,
        irreps_mo=None,
        irreps_out=None,
        irreps_node_attr=None,
        max_radius=None,
        avg_num_neighbors=None,
        norm_cfg=None,
    ):
        super().__init__()
        self.irreps_input = irreps_input
        self.projection = e3nn.o3.Linear(irreps_input, irreps_hidden)
        self.irreps_out = self.projection.irreps_out
        self.output_layout = "mul_ir"
        self.norm = norm_cfg(self.irreps_out) if norm_cfg is not None else None

    def forward(self, x):
        feats = x["x"] if "x" in x else x["mo_embeddings"]
        feats = self.projection(feats)
        if self.norm is not None:
            feats = self.norm(feats)
        return feats


class IdentityCueq(torch.nn.Module):
    def __init__(
        self,
        irreps_input,
        irreps_hidden=None,
        irreps_mo=None,
        irreps_out=None,
        irreps_node_attr=None,
        max_radius=None,
        avg_num_neighbors=None,
        norm_cfg=None,
    ):
        super().__init__()
        self.irreps_input = irreps_input
        self.projection = cuet.Linear(
            irreps_input,
            irreps_hidden,
            layout=cue.ir_mul,
        )
        self.irreps_out = self.projection.irreps_out
        self.output_layout = "ir_mul"
        self.norm = norm_cfg(self.irreps_out) if norm_cfg is not None else None

    def forward(self, x):
        if "x" in x:
            source_layout = "ir_mul"
            feats = x["x"]
        else:
            source_layout = "mul_ir"
            feats = x["mo_embeddings"]
        b, n_mos, n_atoms, n_features = feats.shape
        feats = einops.rearrange(
            feats, "b n_mos n_atoms n_features -> (b n_mos n_atoms) n_features"
        )
        feats = convert_layout(
            feats, self.irreps_input, source=source_layout, target="ir_mul"
        )
        feats = self.projection(feats)
        feats = einops.rearrange(
            feats,
            "(b n_mos n_atoms) n_features -> b n_mos n_atoms n_features",
            b=b,
            n_mos=n_mos,
            n_atoms=n_atoms,
        )
        if self.norm is not None:
            feats = self.norm(feats)
        return feats
