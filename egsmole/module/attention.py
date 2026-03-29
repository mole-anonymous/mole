import einops
import torch
import e3nn
import cuequivariance_torch as cuet
import cuequivariance as cue


class SimpleDotProductAttention(torch.nn.Module):
    def __init__(self, irreps_input, irreps_latent, n_heads=4, use_log=True):
        super().__init__()
        self.irreps_input = irreps_input
        self.irreps_latent = irreps_latent
        if use_log:
            self.multiplier = 2
        else:
            self.multiplier = 1
        self.n_heads = n_heads
        self.use_log = use_log

        self.Wq = e3nn.o3.Linear(
            irreps_input,
            (e3nn.o3.Irreps(str(irreps_latent)) * n_heads * self.multiplier),
        )
        self.Wk = e3nn.o3.Linear(
            irreps_input,
            (e3nn.o3.Irreps(str(irreps_latent)) * n_heads * self.multiplier),
        )
        self.Wv = e3nn.o3.Linear(
            irreps_input, (e3nn.o3.Irreps(str(irreps_input)) * n_heads)
        )
        self.head_weights = torch.nn.Parameter(torch.randn(n_heads))

        self.softmax = torch.nn.Softmax(dim=-2)

    def forward(self, x, smooth_distance, interaction_mask=None):
        batch_size, n_mos, n_atoms, n_features = x.shape
        q = self.Wq(x)
        k = self.Wk(x)
        v = self.Wv(x)

        q = einops.rearrange(
            q,
            "b n_mos n_atoms (n_heads multiplier irreps) -> b n_mos n_heads multiplier (n_atoms irreps)",
            b=batch_size,
            n_mos=n_mos,
            n_atoms=n_atoms,
            n_heads=self.n_heads,
            multiplier=self.multiplier,
        )
        k = einops.rearrange(
            k,
            "b n_mos n_atoms (n_heads multiplier irreps) -> b n_mos n_heads multiplier (n_atoms irreps)",
            b=batch_size,
            n_mos=n_mos,
            n_atoms=n_atoms,
            n_heads=self.n_heads,
            multiplier=self.multiplier,
        )
        v = einops.rearrange(
            v,
            "b n_mos n_atoms (n_heads irreps) -> b n_mos n_atoms n_heads irreps",
            b=batch_size,
            n_mos=n_mos,
            n_atoms=n_atoms,
            n_heads=self.n_heads,
        )

        q = q / (torch.linalg.norm(q, dim=-1, keepdim=True) + 1e-9)
        k = k / (torch.linalg.norm(k, dim=-1, keepdim=True) + 1e-9)

        # attention_score = (q[:,:,None] * k[:,None]).sum(-1) / (q.shape[-1]**0.5)
        attention_score = einops.einsum(
            q,
            k,
            "b n_mos1 n_heads multiplier features, b n_mos2 n_heads multiplier features -> b n_mos1 n_mos2 n_heads multiplier",
        )  # / (q.shape[-1]**0.5)

        if self.use_log:
            attention = self.softmax(
                attention_score[..., 0]
                + torch.log(torch.abs(attention_score[..., 1]) + 1e-24)
            )
        else:
            attention = self.softmax(attention_score[..., 0])

        out = (attention[:, :, :, None, ..., None] * v[:, None]).sum(-4)
        out = einops.einsum(
            out,
            self.head_weights,
            "b n_mos n_atoms n_heads n_features, n_heads -> b n_mos n_atoms n_features",
        )

        # return out, attention_score, attention
        return out


class SignEquivariantDotProductAttention(torch.nn.Module):
    def __init__(
        self,
        irreps_input,
        irreps_latent,
        n_heads=4,
        normalize_values=False,
        normalize_post_attention=False,
    ):
        super().__init__()
        self.irreps_input = irreps_input
        self.irreps_latent = irreps_latent
        self.normalize_values = normalize_values
        self.n_heads = n_heads
        self.normalize_post_attention = normalize_post_attention

        self.Wq = e3nn.o3.Linear(
            irreps_input,
            (e3nn.o3.Irreps(str(irreps_latent)) * n_heads),
        )
        self.Wk = e3nn.o3.Linear(
            irreps_input,
            (e3nn.o3.Irreps(str(irreps_latent)) * n_heads),
        )
        self.Wv = e3nn.o3.Linear(
            irreps_input, (e3nn.o3.Irreps(str(irreps_input)) * n_heads)
        )
        self.head_weights = torch.nn.Parameter(torch.randn(n_heads))

    def forward(self, x):
        batch_size, n_mos, n_atoms, n_features = x.shape
        q = self.Wq(x)
        k = self.Wk(x)
        v = self.Wv(x)

        q = einops.rearrange(
            q,
            "b n_mos n_atoms (n_heads irreps) -> b n_mos n_heads (n_atoms irreps)",
            b=batch_size,
            n_mos=n_mos,
            n_atoms=n_atoms,
            n_heads=self.n_heads,
        )
        k = einops.rearrange(
            k,
            "b n_mos n_atoms (n_heads irreps) -> b n_mos n_heads (n_atoms irreps)",
            b=batch_size,
            n_mos=n_mos,
            n_atoms=n_atoms,
            n_heads=self.n_heads,
        )
        v = einops.rearrange(
            v,
            "b n_mos n_atoms (n_heads irreps) -> b n_mos n_heads (n_atoms irreps)",
            b=batch_size,
            n_mos=n_mos,
            n_atoms=n_atoms,
            n_heads=self.n_heads,
        )
        if self.normalize_values:
            v = v / (torch.linalg.norm(v, dim=-1, keepdim=True) + 1e-9)

        v = einops.rearrange(
            v,
            "b n_mos n_heads (n_atoms irreps) -> b n_mos n_atoms n_heads irreps",
            b=batch_size,
            n_mos=n_mos,
            n_atoms=n_atoms,
            n_heads=self.n_heads,
        )

        q = q / (torch.linalg.norm(q, dim=-1, keepdim=True) + 1e-9)
        k = k / (torch.linalg.norm(k, dim=-1, keepdim=True) + 1e-9)

        attention = einops.einsum(
            q,
            k,
            "b n_mos1 n_heads features, b n_mos2 n_heads features -> b n_mos1 n_mos2 n_heads",
        )

        out = einops.einsum(
            attention,
            v,
            "b n_mos1 n_mos2 n_heads, b n_mos2 n_atoms n_heads irreps -> b n_mos1 n_atoms n_heads irreps",
        )
        if self.normalize_post_attention:
            out = einops.rearrange(
                out,
                "b n_mos n_atoms n_heads n_features -> b n_mos n_heads (n_atoms n_features)",
                b=batch_size,
                n_mos=n_mos,
                n_atoms=n_atoms,
                n_heads=self.n_heads,
                n_features=n_features,
            )
            out = out / (torch.linalg.norm(out, dim=-1, keepdim=True) + 1e-9)
            out = einops.rearrange(
                out,
                "b n_mos n_heads (n_atoms n_features) -> b n_mos n_atoms n_heads n_features",
                b=batch_size,
                n_mos=n_mos,
                n_atoms=n_atoms,
            )

        out = einops.einsum(
            out,
            self.head_weights,
            "b n_mos n_atoms n_heads n_features, n_heads -> b n_mos n_atoms n_features",
        )

        return out


class SignEquivariantDotProductAttentionCueq(torch.nn.Module):
    def __init__(
        self,
        irreps_input,
        irreps_latent,
        n_heads=4,
        normalize_values=False,
        normalize_post_attention=False,
    ):
        super().__init__()
        self.irreps_input = irreps_input
        self.irreps_latent = irreps_latent
        self.normalize_values = normalize_values
        self.n_heads = n_heads
        self.normalize_post_attention = normalize_post_attention
        self.Wq = cuet.Linear(
            irreps_input,
            (e3nn.o3.Irreps(str(irreps_latent)) * n_heads),
            layout=cue.ir_mul,
        )
        self.Wk = cuet.Linear(
            irreps_input,
            (e3nn.o3.Irreps(str(irreps_latent)) * n_heads),
            layout=cue.ir_mul,
        )
        self.Wv = cuet.Linear(
            irreps_input,
            (e3nn.o3.Irreps(str(irreps_input)) * n_heads),
            layout=cue.ir_mul,
        )
        self.head_weights = torch.nn.Parameter(torch.randn(n_heads))

    def forward(self, x):
        batch_size, n_mos, n_atoms, n_features = x.shape
        x = einops.rearrange(
            x, "b n_mos n_atoms n_features -> (b n_mos n_atoms) n_features"
        )
        q = self.Wq(x)
        k = self.Wk(x)
        v = self.Wv(x)
        q = einops.rearrange(
            q,
            "(b n_mos n_atoms) (n_heads irreps) -> b n_mos n_heads (n_atoms irreps)",
            b=batch_size,
            n_mos=n_mos,
            n_atoms=n_atoms,
            n_heads=self.n_heads,
        )
        k = einops.rearrange(
            k,
            "(b n_mos n_atoms) (n_heads irreps) -> b n_mos n_heads (n_atoms irreps)",
            b=batch_size,
            n_mos=n_mos,
            n_atoms=n_atoms,
            n_heads=self.n_heads,
        )
        v = einops.rearrange(
            v,
            "(b n_mos n_atoms) (n_heads irreps) -> b n_mos n_heads (n_atoms irreps)",
            b=batch_size,
            n_mos=n_mos,
            n_atoms=n_atoms,
            n_heads=self.n_heads,
        )

        if self.normalize_values:
            v = v / (torch.linalg.norm(v, dim=-1, keepdim=True) + 1e-9)

        v = einops.rearrange(
            v,
            "b n_mos n_heads (n_atoms irreps) -> b n_mos n_atoms n_heads irreps",
            b=batch_size,
            n_mos=n_mos,
            n_atoms=n_atoms,
            n_heads=self.n_heads,
        )

        q = q / (torch.linalg.norm(q, dim=-1, keepdim=True) + 1e-9)
        k = k / (torch.linalg.norm(k, dim=-1, keepdim=True) + 1e-9)

        attention = einops.einsum(
            q,
            k,
            "b n_mos1 n_heads features, b n_mos2 n_heads features -> b n_mos1 n_mos2 n_heads",
        )

        out = einops.einsum(
            attention,
            v,
            "b n_mos1 n_mos2 n_heads, b n_mos2 n_atoms n_heads irreps -> b n_mos1 n_atoms n_heads irreps",
        )
        if self.normalize_post_attention:
            out = einops.rearrange(
                out,
                "b n_mos n_atoms n_heads n_features -> b n_mos n_heads (n_atoms n_features)",
                b=batch_size,
                n_mos=n_mos,
                n_atoms=n_atoms,
                n_heads=self.n_heads,
                n_features=n_features,
            )
            out = out / (torch.linalg.norm(out, dim=-1, keepdim=True) + 1e-9)
            out = einops.rearrange(
                out,
                "b n_mos n_heads (n_atoms n_features) -> b n_mos n_atoms n_heads n_features",
                b=batch_size,
                n_mos=n_mos,
                n_atoms=n_atoms,
            )

        out = einops.einsum(
            out,
            self.head_weights,
            "b n_mos n_atoms n_heads n_features, n_heads -> b n_mos n_atoms n_features",
        )

        return out
