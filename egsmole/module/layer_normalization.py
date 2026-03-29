import torch
import torch.nn as nn


from egsmole.utils.irrep_utils import get_n_elements_per_l, get_n_channels_per_l
from egsmole.utils.irrep_utils import convert_layout
from cuequivariance import Irreps as CueIrreps


class SeparableEquivariantLayerNorm(nn.Module):
    def __init__(
        self,
        irreps_hidden,
        eps=1,
        train_eps=True,
        eps_granularity="channel_wise",
        layout="mul_ir",
    ):
        """
        Args:
            d_model: Size of the model
            eps: Initial epsilon value for numerical stability and range of the features
            train_eps: Whether to train the epsilon value


        Layer normalization that normalizes the feature along channels. l>0 features are normalized with respect to their norm.

        """

        super().__init__()

        if type(irreps_hidden) == CueIrreps:
            use_cue = True
            self.n_0_order = irreps_hidden.muls[0]
            self.n_non0_order = sum(irreps_hidden.muls) - self.n_0_order

        else:
            use_cue = False
            self.n_0_order = irreps_hidden.ls.count(0)
            self.n_non0_order = len(irreps_hidden.ls) - self.n_0_order

        self.gamma0 = nn.Parameter(torch.ones(self.n_0_order))
        # self.beta0 = nn.Parameter(torch.zeros(self.n_0_order))
        self.eps_granularity = eps_granularity
        self.irreps_hidden = irreps_hidden
        self.layout = layout
        if train_eps:
            if eps_granularity == "single":
                self.eps_0 = nn.Parameter(torch.tensor(eps, requires_grad=True))
                self.eps_rest = self.eps_0

            elif eps_granularity == "channel_wise":
                self.eps_0 = nn.Parameter(
                    torch.tensor(torch.ones(self.n_0_order) * eps, requires_grad=True)
                )
                self.eps_rest = torch.concatenate(
                    [self.eps_0 for _ in range(len(irreps_hidden) - 1)]
                )

            elif eps_granularity == "individual":
                self.eps_0 = nn.Parameter(
                    torch.tensor(torch.ones(self.n_0_order) * eps, requires_grad=True)
                )
                self.eps_rest = nn.Parameter(
                    torch.tensor(
                        torch.ones(self.n_non0_order) * eps, requires_grad=True
                    )
                )

            else:
                raise ValueError(f"Invalid eps_granularity: {eps_granularity}")

        else:
            self.eps = torch.tensor(eps)

        if self.n_non0_order > 0:
            self.gamma = nn.Parameter(torch.ones(self.n_non0_order))
            self.n_elements_per_l = get_n_elements_per_l(irreps_hidden)
            self.n_channels_per_l = get_n_channels_per_l(irreps_hidden)

            if use_cue:
                weight_mask_values = []
                max_l = max(
                    idx for idx, mul in enumerate(irreps_hidden.muls) if mul > 0
                )
                for l_idx, mul in enumerate(irreps_hidden.muls):
                    n_elements_l = self.n_elements_per_l[l_idx]  # (2*l + 1) * mul
                    weight = 1 / (max_l * n_elements_l)
                    for _ in range(mul):
                        weight_mask_values.extend([weight] * (2 * l_idx + 1))
                self.register_buffer(
                    "weight_mask_base",
                    torch.tensor(weight_mask_values, dtype=torch.float32)[
                        self.n_0_order :
                    ],
                )
            else:
                self.register_buffer(
                    "weight_mask_base",
                    torch.tensor(
                        [
                            1 / (max(irreps_hidden.ls) * self.n_elements_per_l[i])
                            for i in irreps_hidden.ls
                            for _ in range(2 * i + 1)
                        ],
                        dtype=torch.float32,
                    )[self.n_0_order :],
                )

            self.register_buffer(
                "n_elements_per_channel",
                torch.repeat_interleave(
                    torch.tensor(
                        [
                            2 * l + 1
                            for l in range(1, len(self.n_channels_per_l[1:]) + 1)
                        ]
                    ),
                    torch.tensor(self.n_channels_per_l[1:]),
                ),
            )
            # [3, 5], [3, 2, 1] -> [3, 3, 5]

    def forward(self, x):
        x = convert_layout(x, self.irreps_hidden, source=self.layout, target="mul_ir")
        x0 = x[..., : self.n_0_order]
        mu0 = x0.mean(-1, keepdim=True)
        # (n_batch, n_mo, n_atom, 1)
        sigma0 = (
            torch.sqrt(x0.var(-1, unbiased=False, keepdim=True) + torch.abs(self.eps_0))
            + 1e-6
        )
        # (n_batch, n_mo, n_atom, 1)
        x_out = self.gamma0 * ((x0 - mu0) / sigma0)

        weight_mask = self.weight_mask_base.view(*([1] * (x.ndim - 1)), -1)

        if self.n_non0_order > 0:
            if self.eps_granularity == "single":
                self.eps_rest = self.eps_0
            elif self.eps_granularity == "channel_wise":
                self.eps_rest = torch.repeat_interleave(
                    self.eps_0, len(self.irreps_hidden) - 1
                )

            xl = x[..., self.n_0_order :]
            sigma = (
                torch.sqrt(
                    (xl**2 * weight_mask).sum(-1, keepdim=True)
                    + torch.abs(self.eps_rest)
                )
                + 1e-6
            )
            extended_gamma = torch.repeat_interleave(
                self.gamma, self.n_elements_per_channel
            )
            if self.eps_granularity == "single":
                extended_sigma = sigma
            else:
                extended_sigma = torch.repeat_interleave(
                    sigma, self.n_elements_per_channel, dim=-1
                )

            xl_out = extended_gamma * (xl / extended_sigma)

            x_out = torch.cat((x_out, xl_out), dim=-1)
        return convert_layout(
            x_out, self.irreps_hidden, source="mul_ir", target=self.layout
        )
