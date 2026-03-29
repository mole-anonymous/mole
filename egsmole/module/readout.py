import einops
import e3nn
import torch
import torch.nn as nn
from e3nn import o3
from torch.utils.checkpoint import checkpoint

try:
    import cuequivariance as cue
    import cuequivariance_torch as cuet
except ImportError:
    cue = None
    cuet = None

from egsmole.module.nn import ResidualBlock
from egsmole.utils.irrep_utils import (
    convert_layout,
    get_mid_and_instructions,
    get_mid_and_instructions_uuu,
    irreps_union,
)


class SingleToPairFeaturesModule(nn.Module):
    def __init__(
        self,
        irreps_input,
        irreps_hidden=None,
        share_weights=False,
        use_elementwise=True,
    ):
        super().__init__()
        self.use_elementwise = use_elementwise
        if use_elementwise:
            irreps_filter_out = [
                o3.Irreps(irreps_hidden)[i].ir
                for i in range(len(o3.Irreps(str(irreps_hidden))))
            ]

            irreps_mid, instructions = get_mid_and_instructions_uuu(
                irreps_input, irreps_input, irreps_filter_out
            )
            self.tp_ocvi1 = o3.TensorProduct(
                irreps_input,
                irreps_input,
                irreps_mid,
                instructions,
            )
            self.tp_ocvi2 = o3.TensorProduct(
                irreps_input,
                irreps_input,
                irreps_mid,
                instructions,
            )
            projection_irreps = irreps_union(
                self.tp_ocvi1.irreps_out, o3.Irreps(irreps_hidden)
            )
            self.projection = o3.Linear(
                self.tp_ocvi1.irreps_out, o3.Irreps(projection_irreps).simplify()
            )

            self.irreps_out = self.projection.irreps_out

        else:
            self.tp_ocvi1 = o3.FullyConnectedTensorProduct(
                irreps_input, irreps_input, irreps_hidden, internal_weights=True
            )
            if share_weights:
                self.tp_ocvi2 = self.tp_ocvi1
            else:
                self.tp_ocvi2 = o3.FullyConnectedTensorProduct(
                    irreps_input, irreps_input, irreps_hidden, internal_weights=True
                )

            self.irreps_out = self.tp_ocvi1.irreps_out

    def forward(self, x, max_n_oc):
        f_ik = self.tp_ocvi1(x[:, :max_n_oc][:, :, None], x[:, max_n_oc:][:, None])
        f_jl = self.tp_ocvi2(x[:, :max_n_oc][:, :, None], x[:, max_n_oc:][:, None])

        if self.use_elementwise:
            f_ik = self.projection(f_ik)
            f_jl = self.projection(f_jl)

        # (n_batch, n_oc, n_vi, n_atoms, n_features),(n_batch, n_oc, n_vi, n_atoms, n_features)
        return f_ik, f_jl


class BasePairToQuadrupleFeaturesModule(nn.Module):
    def __init__(
        self,
        irreps_input,
        irreps_hidden,
        use_chunk=False,
        chunk_size=None,
        chunk_type=None,
    ):
        super().__init__()
        self.irreps_input = e3nn.o3.Irreps(str(irreps_input))
        self.irreps_hidden = e3nn.o3.Irreps(str(irreps_hidden))
        self.use_chunk = use_chunk
        self.chunk_size = chunk_size
        self.chunk_type = chunk_type

    def forward(self, f_ik, f_jl, max_n_oc, max_n_vi):
        n_batch, n_oc, n_vi, n_atoms, n_features = f_ik.shape
        device, dtype = f_ik.device, f_ik.dtype

        if self.use_chunk:
            if self.chunk_size is None or self.chunk_type is None:
                raise ValueError(
                    "chunk_size and chunk_type must be specified when use_chunk is True"
                )
            f_ijkl = self._process_with_chunking(
                f_ik, f_jl, n_batch, max_n_oc, max_n_vi, n_atoms, device, dtype
            )
        else:
            f_ijkl = self._compute_features(f_ik, f_jl)

        return f_ijkl

    def _compute_features(self, f_ik, f_jl):
        """To be implemented by subclasses"""
        raise NotImplementedError

    def _process_with_chunking(
        self, f_ij1, f_ij2, n_batch, max_n_oc, max_n_vi, n_atoms, device, dtype
    ):
        p_temp = torch.zeros(
            n_batch,
            max_n_oc,
            max_n_oc,
            max_n_vi,
            max_n_vi,
            device=device,
            dtype=dtype,
        )

        if self.chunk_type == "oc":
            for i in range(0, max_n_oc, self.chunk_size):
                oc_chunk = f_ij1[:, i : i + self.chunk_size]
                result_chunk = checkpoint(
                    self._forward_chunk,
                    oc_chunk,
                    f_ij2,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
                p_temp[:, i : i + self.chunk_size] = result_chunk

        elif self.chunk_type == "vi":
            for i in range(0, max_n_vi, self.chunk_size):
                vi_chunk = f_ij2[:, :, i : i + self.chunk_size]
                result_chunk = checkpoint(
                    self._forward_chunk,
                    f_ij1,
                    vi_chunk,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
                p_temp[:, :, :, :, i : i + self.chunk_size] = result_chunk

        elif self.chunk_type == "ocvi":
            for i in range(0, max_n_oc, self.chunk_size):
                oc_chunk = f_ij1[:, i : i + self.chunk_size]
                for j in range(0, max_n_vi, self.chunk_size):
                    vi_chunk = f_ij2[:, :, j : j + self.chunk_size]
                    result_chunk = checkpoint(
                        self._forward_chunk,
                        oc_chunk,
                        vi_chunk,
                        use_reentrant=False,
                        preserve_rng_state=False,
                    )
                    p_temp[
                        :, i : i + self.chunk_size, :, :, j : j + self.chunk_size
                    ] = result_chunk

        else:
            raise ValueError(f"Unsupported chunk_type: {self.chunk_type}")

        return p_temp

    def _forward_chunk(self, oc_chunk, vi_chunk):
        return self._compute_features(oc_chunk, vi_chunk)


class DotProductPairToQuadrupleFeaturesModule(BasePairToQuadrupleFeaturesModule):
    def __init__(
        self,
        irreps_input,
        irreps_hidden,
        use_chunk=False,
        chunk_size=None,
        chunk_type=None,
    ):
        super().__init__(irreps_input, irreps_hidden, use_chunk, chunk_size, chunk_type)

    def _compute_features(self, f_ik, f_jl):
        n_features = f_ik.shape[-1]
        tp_ijkl = einops.einsum(
            f_ik,
            f_jl,
            "n_batch n_oc1 n_vi1 n_atoms n_features, n_batch n_oc2 n_vi2 n_atoms n_features -> n_batch n_oc1 n_oc2 n_vi1 n_vi2",
        ) / torch.sqrt(torch.tensor(n_features, dtype=f_ik.dtype, device=f_ik.device))

        return tp_ijkl


class TensorProductPairToQuadrupleFeaturesModule(BasePairToQuadrupleFeaturesModule):
    def __init__(
        self,
        irreps_input,
        irreps_hidden,
        use_chunk=False,
        chunk_size=None,
        chunk_type=None,
    ):
        super().__init__(
            irreps_input,
            irreps_hidden,
            use_chunk=use_chunk,
            chunk_size=chunk_size,
            chunk_type=chunk_type,
        )
        irreps_mid, instructions = get_mid_and_instructions(
            self.irreps_input, self.irreps_hidden, e3nn.o3.Irreps("1x0e")
        )
        self.tp_ijkl = o3.TensorProduct(
            self.irreps_input,
            self.irreps_input,
            irreps_mid,
            instructions,
        )

    def _compute_features(self, f_ik, f_jl):
        return (
            self.tp_ijkl(f_ik[:, :, :, None, None], f_jl[:, None, None])
            .swapaxes(2, 3)
            .sum(-2)
            .mean(-1)
        )


class FusedInvariantContraction(nn.Module):
    """Fused invariant contraction for pair features.

    This is equivalent to:
        o3.ElementwiseTensorProduct(irreps, irreps, filter_ir_out=("0e",), irrep_normalization="norm")
    followed by atom summation, but avoids materializing the large 7D intermediate.
    """

    def __init__(self, irreps, learnable_mul_weights=False):
        super().__init__()
        self.irreps = o3.Irreps(irreps)
        self.learnable_mul_weights = learnable_mul_weights

        self._block_info = []  # (start, end, mul, dim, scale)
        offset = 0
        n_scalars = 0
        for idx, (mul, ir) in enumerate(self.irreps):
            dim = 2 * ir.l + 1
            scale = dim**0.5  # sqrt(2l+1)
            self._block_info.append((offset, offset + mul * dim, mul, dim, scale))
            if self.learnable_mul_weights:
                self.register_parameter(f"_mul_w_{idx}", nn.Parameter(torch.ones(mul)))
            offset += mul * dim
            n_scalars += mul

        self.n_scalars = n_scalars

    def forward(self, f_ik, f_jl):
        # f_ik: (B, No1, Nv1, Na, F), f_jl: (B, No2, Nv2, Na, F)
        B, No1, Nv1, Na, _ = f_ik.shape
        No2, Nv2 = f_jl.shape[1], f_jl.shape[2]

        results = []
        for idx, (start, end, mul, dim, scale) in enumerate(self._block_info):
            ik_block = f_ik[..., start:end].reshape(B, No1, Nv1, Na, mul, dim)
            jl_block = f_jl[..., start:end].reshape(B, No2, Nv2, Na, mul, dim)

            result_block = scale * torch.einsum(
                "bikamd,bjlamd->bijklm", ik_block, jl_block
            )
            if self.learnable_mul_weights:
                mul_w = getattr(self, f"_mul_w_{idx}")
                result_block = result_block * mul_w.reshape(1, 1, 1, 1, 1, mul)
            results.append(result_block)

        return torch.cat(results, dim=-1)


class MLPPairToQuadrupleFeaturesModule(BasePairToQuadrupleFeaturesModule):
    def __init__(
        self,
        irreps_input,
        irreps_hidden,
        use_chunk=False,
        chunk_size=None,
        chunk_type=None,
        n_residual_blocks=1,
        n_mlp_neurons=6,
        normalization_epsilon=1e-6,
        train_normalization_epsilon=False,
        use_fused_invariant=False,
        fused_learnable_mul_weights=False,
    ):
        super().__init__(irreps_input, irreps_hidden, use_chunk, chunk_size, chunk_type)
        self.irreps_input = e3nn.o3.Irreps(str(irreps_input))
        self.irreps_hidden = e3nn.o3.Irreps(str(irreps_hidden))
        self.use_fused_invariant = use_fused_invariant
        if train_normalization_epsilon:
            self.normalization_epsilon = torch.nn.Parameter(
                torch.tensor(normalization_epsilon)
            )
        else:
            self.normalization_epsilon = torch.tensor(normalization_epsilon)

        self.projection = o3.Linear(self.irreps_input, self.irreps_hidden)
        if use_fused_invariant:
            self.fused_invariant = FusedInvariantContraction(
                self.irreps_hidden, learnable_mul_weights=fused_learnable_mul_weights
            )
        else:
            self.dot_product_features = o3.ElementwiseTensorProduct(
                self.irreps_hidden,
                self.irreps_hidden,
                filter_ir_out=("0e",),
                irrep_normalization="norm",
            )

        n_input_features = self.irreps_hidden.num_irreps
        self.net = nn.Sequential(
            nn.Linear(n_input_features, n_mlp_neurons, bias=False),
            *[
                ResidualBlock(n_mlp_neurons, n_mlp_neurons)
                for _ in range(n_residual_blocks)
            ],
            nn.Linear(n_mlp_neurons, 1, bias=False),
        )

    def _compute_features(self, f_ik, f_jl):
        f_ik = f_ik / (
            torch.linalg.norm(
                einops.rearrange(
                    f_ik,
                    "n_batch n_oc n_vi n_atoms n_features -> n_batch n_oc n_vi (n_atoms n_features)",
                ),
                dim=-1,
                keepdim=True,
            )[..., None]
            + torch.abs(self.normalization_epsilon)
            + 1e-6
        )
        f_jl = f_jl / (
            torch.linalg.norm(
                einops.rearrange(
                    f_jl,
                    "n_batch n_oc n_vi n_atoms n_features -> n_batch n_oc n_vi (n_atoms n_features)",
                ),
                dim=-1,
                keepdim=True,
            )[..., None]
            + torch.abs(self.normalization_epsilon)
            + 1e-6
        )

        f_ik = self.projection(f_ik)
        f_jl = self.projection(f_jl)
        if self.use_fused_invariant:
            f_ijkl_features = self.fused_invariant(f_ik, f_jl)
        else:
            f_ijkl_features = self.dot_product_features(
                f_ik[:, :, None, :, None], f_jl[:, None, :, None, :]
            ).sum(-2)
        f_ijkl = self.net(f_ijkl_features)[..., 0]

        return f_ijkl


class GeneralT2Readout(nn.Module):
    def __init__(
        self,
        irreps_input,
        single_to_pair_feature_module_cfg,
        pair_to_quadruple_feature_module_cfg,
        input_layout="mul_ir",
    ):
        super().__init__()
        self.irreps_input = o3.Irreps(str(irreps_input))
        self.input_layout = input_layout

        self.single_to_pair_feature_module = single_to_pair_feature_module_cfg(
            irreps_input=irreps_input,
        )

        self.pair_to_quadruple_feature_module = pair_to_quadruple_feature_module_cfg(
            irreps_input=self.single_to_pair_feature_module.irreps_out,
        )

    def forward(self, x):
        features = x["x"]
        if self.input_layout == "ir_mul":
            features = convert_layout(
                features,
                self.irreps_input,
                source="ir_mul",
                target="mul_ir",
            )

        n_batch, n_mos, n_atoms, n_features = features.shape
        max_n_oc = x["t1_ccsd"].shape[1]
        max_n_vi = n_mos - max_n_oc

        f_ik, f_jl = self.single_to_pair_feature_module(features, max_n_oc)
        p_ijkl = self.pair_to_quadruple_feature_module(f_ik, f_jl, max_n_oc, max_n_vi)

        f_ijkl = 0.5 * (p_ijkl + p_ijkl.permute(0, 2, 1, 4, 3))
        return f_ijkl


#####################################################
#################### T1 Readout #####################
#####################################################


class FusedInvariantContractionT1(nn.Module):
    """Fused invariant contraction for T1 pair features.

    Equivalent to ElementwiseTensorProduct(..., filter_ir_out=("0e",), irrep_normalization="norm")
    followed by atom summation, without materializing (B, No, Nv, Na, F).
    """

    def __init__(self, irreps, learnable_mul_weights=False):
        super().__init__()
        self.irreps = o3.Irreps(str(irreps))
        self.learnable_mul_weights = learnable_mul_weights
        self._block_info = []  # (start, end, mul, dim, scale)
        offset = 0
        n_scalars = 0
        for idx, (mul, ir) in enumerate(self.irreps):
            dim = 2 * ir.l + 1
            scale = dim**0.5
            self._block_info.append((offset, offset + mul * dim, mul, dim, scale))
            if self.learnable_mul_weights:
                self.register_parameter(f"_mul_w_{idx}", nn.Parameter(torch.ones(mul)))
            offset += mul * dim
            n_scalars += mul
        self.n_scalars = n_scalars

    def forward(self, f_i, f_k):
        # f_i: (B, No, Na, F), f_k: (B, Nv, Na, F)
        bsz, n_oc, _, _ = f_i.shape
        n_vi = f_k.shape[1]
        results = []
        for idx, (start, end, mul, dim, scale) in enumerate(self._block_info):
            i_block = f_i[..., start:end].reshape(bsz, n_oc, f_i.shape[2], mul, dim)
            k_block = f_k[..., start:end].reshape(bsz, n_vi, f_k.shape[2], mul, dim)
            block = scale * torch.einsum("binmd,bjnmd->bijm", i_block, k_block)
            if self.learnable_mul_weights:
                mul_w = getattr(self, f"_mul_w_{idx}")
                block = block * mul_w.reshape(1, 1, 1, mul)
            results.append(block)
        return torch.cat(results, dim=-1)


class MLPSingleToPairFeaturesModule(torch.nn.Module):
    def __init__(
        self,
        irreps_input,
        irreps_hidden,
        n_residual_blocks=1,
        n_mlp_neurons=6,
        normalization_epsilon=1e-6,
        train_normalization_epsilon=True,
    ):
        super().__init__()
        self.irreps_input = e3nn.o3.Irreps(str(irreps_input))
        self.irreps_hidden = e3nn.o3.Irreps(str(irreps_hidden))
        if train_normalization_epsilon:
            self.normalization_epsilon = torch.nn.Parameter(
                torch.tensor(normalization_epsilon)
            )
        else:
            self.normalization_epsilon = torch.tensor(normalization_epsilon)

        self.projection = o3.Linear(self.irreps_input, self.irreps_hidden)
        self.dot_product_features = o3.ElementwiseTensorProduct(
            self.irreps_hidden,
            self.irreps_hidden,
            filter_ir_out=("0e",),
            irrep_normalization="norm",
        )

        self.net = nn.Sequential(
            nn.Linear(self.irreps_hidden.num_irreps, n_mlp_neurons, bias=False),
            *[
                ResidualBlock(n_mlp_neurons, n_mlp_neurons)
                for _ in range(n_residual_blocks)
            ],
            nn.Linear(n_mlp_neurons, 1, bias=False),
        )

    def forward(self, f_i, f_k):

        f_i = f_i / (
            torch.linalg.norm(
                einops.rearrange(
                    f_i,
                    "n_batch n_oc n_atoms n_features -> n_batch n_oc (n_atoms n_features)",
                ),
                dim=-1,
                keepdim=True,
            )[..., None]
            + torch.abs(self.normalization_epsilon)
            + 1e-6
        )
        f_k = f_k / (
            torch.linalg.norm(
                einops.rearrange(
                    f_k,
                    "n_batch n_vi n_atoms n_features -> n_batch n_vi (n_atoms n_features)",
                ),
                dim=-1,
                keepdim=True,
            )[..., None]
            + torch.abs(self.normalization_epsilon)
            + 1e-6
        )

        f_i = self.projection(f_i)
        f_k = self.projection(f_k)
        f_ik_features = self.dot_product_features(f_i[:, :, None], f_k[:, None]).sum(-2)
        f_ik = self.net(f_ik_features)[..., 0]

        return f_ik


class MLPSingleToPairFeaturesModuleFused(torch.nn.Module):
    def __init__(
        self,
        irreps_input,
        irreps_hidden,
        n_residual_blocks=1,
        n_mlp_neurons=6,
        normalization_epsilon=1e-6,
        train_normalization_epsilon=True,
        fused_learnable_mul_weights=False,
    ):
        super().__init__()
        self.irreps_input = o3.Irreps(str(irreps_input))
        self.irreps_hidden = o3.Irreps(str(irreps_hidden))
        if train_normalization_epsilon:
            self.normalization_epsilon = torch.nn.Parameter(
                torch.tensor(normalization_epsilon)
            )
        else:
            self.normalization_epsilon = torch.tensor(normalization_epsilon)

        self.projection = o3.Linear(self.irreps_input, self.irreps_hidden)
        self.fused_invariant = FusedInvariantContractionT1(
            self.irreps_hidden, learnable_mul_weights=fused_learnable_mul_weights
        )
        self.net = nn.Sequential(
            nn.Linear(self.fused_invariant.n_scalars, n_mlp_neurons, bias=False),
            *[
                ResidualBlock(n_mlp_neurons, n_mlp_neurons)
                for _ in range(n_residual_blocks)
            ],
            nn.Linear(n_mlp_neurons, 1, bias=False),
        )

    def forward(self, f_i, f_k):
        f_i = f_i / (
            torch.linalg.norm(
                einops.rearrange(
                    f_i,
                    "n_batch n_oc n_atoms n_features -> n_batch n_oc (n_atoms n_features)",
                ),
                dim=-1,
                keepdim=True,
            )[..., None]
            + torch.abs(self.normalization_epsilon)
            + 1e-6
        )
        f_k = f_k / (
            torch.linalg.norm(
                einops.rearrange(
                    f_k,
                    "n_batch n_vi n_atoms n_features -> n_batch n_vi (n_atoms n_features)",
                ),
                dim=-1,
                keepdim=True,
            )[..., None]
            + torch.abs(self.normalization_epsilon)
            + 1e-6
        )

        f_i = self.projection(f_i)
        f_k = self.projection(f_k)
        f_ik_features = self.fused_invariant(f_i, f_k)
        f_ik = self.net(f_ik_features)[..., 0]
        return f_ik


class MLPSingleToPairFeaturesModuleCueq(torch.nn.Module):
    def __init__(
        self,
        irreps_input,
        irreps_hidden,
        n_residual_blocks=1,
        n_mlp_neurons=6,
        normalization_epsilon=1e-6,
        train_normalization_epsilon=True,
    ):
        super().__init__()
        if cue is None or cuet is None:
            raise ImportError(
                "cuequivariance and cuequivariance_torch are required for "
                "MLPSingleToPairFeaturesModuleCueq."
            )

        self.irreps_input = cue.Irreps("O3", irreps_input)
        self.irreps_hidden = cue.Irreps("O3", irreps_hidden)
        if train_normalization_epsilon:
            self.normalization_epsilon = torch.nn.Parameter(
                torch.tensor(normalization_epsilon)
            )
        else:
            self.register_buffer(
                "normalization_epsilon", torch.tensor(normalization_epsilon)
            )

        self.projection = cuet.Linear(
            self.irreps_input,
            self.irreps_hidden,
            layout=cue.ir_mul,
        )
        dot_product_irreps = (
            cue.descriptors.channelwise_tensor_product(
                self.irreps_hidden,
                self.irreps_hidden,
                irreps3_filter=["0e"],
            )
            .outputs[0]
            .irreps
        )
        self.dot_product_features = cuet.ChannelWiseTensorProduct(
            self.irreps_hidden,
            self.irreps_hidden,
            dot_product_irreps,
            layout=cue.ir_mul,
            shared_weights=True,
            internal_weights=False,
            use_fallback=True,
        )
        self.register_buffer(
            "dot_product_weights",
            torch.ones(1, self.dot_product_features.weight_numel),
        )
        self._n_input_features = self.dot_product_features.irreps_out.dim

        self.net = nn.Sequential(
            nn.Linear(self._n_input_features, n_mlp_neurons, bias=False),
            *[
                ResidualBlock(n_mlp_neurons, n_mlp_neurons)
                for _ in range(n_residual_blocks)
            ],
            nn.Linear(n_mlp_neurons, 1, bias=False),
        )

    def forward(self, f_i, f_k):
        f_i = f_i / (
            torch.linalg.norm(
                einops.rearrange(
                    f_i,
                    "n_batch n_oc n_atoms n_features -> n_batch n_oc (n_atoms n_features)",
                ),
                dim=-1,
                keepdim=True,
            )[..., None]
            + torch.abs(self.normalization_epsilon)
            + 1e-6
        )
        f_k = f_k / (
            torch.linalg.norm(
                einops.rearrange(
                    f_k,
                    "n_batch n_vi n_atoms n_features -> n_batch n_vi (n_atoms n_features)",
                ),
                dim=-1,
                keepdim=True,
            )[..., None]
            + torch.abs(self.normalization_epsilon)
            + 1e-6
        )

        n_batch, n_oc, n_atoms, _ = f_i.shape
        n_vi = f_k.shape[1]
        f_i = self.projection(
            einops.rearrange(
                f_i,
                "n_batch n_oc n_atoms n_features -> (n_batch n_oc n_atoms) n_features",
            )
        )
        f_k = self.projection(
            einops.rearrange(
                f_k,
                "n_batch n_vi n_atoms n_features -> (n_batch n_vi n_atoms) n_features",
            )
        )
        f_i = einops.rearrange(
            f_i,
            "(n_batch n_oc n_atoms) n_features -> n_batch n_oc n_atoms n_features",
            n_batch=n_batch,
            n_oc=n_oc,
            n_atoms=n_atoms,
        )
        f_k = einops.rearrange(
            f_k,
            "(n_batch n_vi n_atoms) n_features -> n_batch n_vi n_atoms n_features",
            n_batch=n_batch,
            n_vi=n_vi,
            n_atoms=n_atoms,
        )

        f_i_pairs = f_i[:, :, None].expand(-1, -1, n_vi, -1, -1)
        f_k_pairs = f_k[:, None].expand(-1, n_oc, -1, -1, -1)
        f_i_pairs = einops.rearrange(
            f_i_pairs,
            "n_batch n_oc n_vi n_atoms n_features -> (n_batch n_oc n_vi n_atoms) n_features",
        )
        f_k_pairs = einops.rearrange(
            f_k_pairs,
            "n_batch n_oc n_vi n_atoms n_features -> (n_batch n_oc n_vi n_atoms) n_features",
        )
        f_ik_features = self.dot_product_features(
            f_i_pairs, f_k_pairs, self.dot_product_weights
        )
        f_ik_features = einops.rearrange(
            f_ik_features,
            "(n_batch n_oc n_vi n_atoms) n_features -> n_batch n_oc n_vi n_atoms n_features",
            n_batch=n_batch,
            n_oc=n_oc,
            n_vi=n_vi,
            n_atoms=n_atoms,
        ).sum(-2)
        f_ik = self.net(f_ik_features)[..., 0]

        return f_ik


class MLPSingleToPairFeaturesModuleCueqFused(torch.nn.Module):
    """Fused cueq T1 module for ir_mul layout.

    Avoids materializing (B, No, Nv, Na, F) by contracting atoms+irreps directly.
    """

    def __init__(
        self,
        irreps_input,
        irreps_hidden,
        n_residual_blocks=1,
        n_mlp_neurons=6,
        normalization_epsilon=1e-6,
        train_normalization_epsilon=True,
    ):
        super().__init__()
        if cue is None or cuet is None:
            raise ImportError(
                "cuequivariance and cuequivariance_torch are required for "
                "MLPSingleToPairFeaturesModuleCueqFused."
            )

        self.irreps_input = cue.Irreps("O3", irreps_input)
        self.irreps_hidden = cue.Irreps("O3", irreps_hidden)
        if train_normalization_epsilon:
            self.normalization_epsilon = torch.nn.Parameter(
                torch.tensor(normalization_epsilon)
            )
        else:
            self.register_buffer(
                "normalization_epsilon", torch.tensor(normalization_epsilon)
            )

        self.projection = cuet.Linear(
            self.irreps_input,
            self.irreps_hidden,
            layout=cue.ir_mul,
        )

        # ir_mul block layout: (d, mul) flattened into d * mul.
        self._block_info = []  # (start, end, d, mul, scale)
        offset = 0
        n_input_features = 0
        for l, mul in enumerate(self.irreps_hidden.muls):
            if mul <= 0:
                continue
            d = 2 * l + 1
            width = d * mul
            self._block_info.append((offset, offset + width, d, mul, d**0.5))
            offset += width
            n_input_features += mul

        self.net = nn.Sequential(
            nn.Linear(n_input_features, n_mlp_neurons, bias=False),
            *[
                ResidualBlock(n_mlp_neurons, n_mlp_neurons)
                for _ in range(n_residual_blocks)
            ],
            nn.Linear(n_mlp_neurons, 1, bias=False),
        )

    def forward(self, f_i, f_k):
        f_i = f_i / (
            torch.linalg.norm(
                einops.rearrange(
                    f_i,
                    "n_batch n_oc n_atoms n_features -> n_batch n_oc (n_atoms n_features)",
                ),
                dim=-1,
                keepdim=True,
            )[..., None]
            + torch.abs(self.normalization_epsilon)
            + 1e-6
        )
        f_k = f_k / (
            torch.linalg.norm(
                einops.rearrange(
                    f_k,
                    "n_batch n_vi n_atoms n_features -> n_batch n_vi (n_atoms n_features)",
                ),
                dim=-1,
                keepdim=True,
            )[..., None]
            + torch.abs(self.normalization_epsilon)
            + 1e-6
        )

        n_batch, n_oc, n_atoms, _ = f_i.shape
        n_vi = f_k.shape[1]
        f_i = self.projection(
            einops.rearrange(
                f_i,
                "n_batch n_oc n_atoms n_features -> (n_batch n_oc n_atoms) n_features",
            )
        )
        f_k = self.projection(
            einops.rearrange(
                f_k,
                "n_batch n_vi n_atoms n_features -> (n_batch n_vi n_atoms) n_features",
            )
        )
        f_i = einops.rearrange(
            f_i,
            "(n_batch n_oc n_atoms) n_features -> n_batch n_oc n_atoms n_features",
            n_batch=n_batch,
            n_oc=n_oc,
            n_atoms=n_atoms,
        )
        f_k = einops.rearrange(
            f_k,
            "(n_batch n_vi n_atoms) n_features -> n_batch n_vi n_atoms n_features",
            n_batch=n_batch,
            n_vi=n_vi,
            n_atoms=n_atoms,
        )

        blocks = []
        for start, end, d, mul, scale in self._block_info:
            fi_block = f_i[..., start:end].reshape(n_batch, n_oc, n_atoms, d, mul)
            fk_block = f_k[..., start:end].reshape(n_batch, n_vi, n_atoms, d, mul)
            blocks.append(scale * torch.einsum("biadm,bjadm->bijm", fi_block, fk_block))

        f_ik_features = torch.cat(blocks, dim=-1)
        f_ik = self.net(f_ik_features)[..., 0]
        return f_ik


class GeneralT1Readout(nn.Module):
    def __init__(
        self,
        irreps_input,
        single_to_pair_feature_module_cfg,
    ):
        super().__init__()

        self.single_to_pair_feature_module = single_to_pair_feature_module_cfg(
            irreps_input=irreps_input,
        )

    def forward(self, x):
        n_oc = x["t1_ccsd"].shape[1]

        f_i = x["x"][:, :n_oc]
        f_k = x["x"][:, n_oc:]
        f_ik = self.single_to_pair_feature_module(f_i, f_k)

        return f_ik
