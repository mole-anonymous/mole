import e3nn
import einops
import torch
from e3nn import o3
from e3nn.math import soft_one_hot_linspace
from e3nn.nn import FullyConnectedNet
from e3nn.o3 import TensorProduct
from torch_scatter import scatter

from egsmole.mace_layer.mace_layers import MACE_layer
from egsmole.utils.data_utils import *
from egsmole.utils.irrep_utils import *
from egsmole.utils.hf_utils import element_to_index


class SimpleSquare(torch.nn.Module):
    def __init__(self, irreps_input) -> None:
        super().__init__()
        self.tp = e3nn.o3.TensorSquare(irreps_input, normalization="component")
        self.irreps_out = self.tp.irreps_out

    def forward(self, x):
        return self.tp(x)


class SquareAndLinear(torch.nn.Module):
    def __init__(self, irreps_input, n_channels) -> None:
        super().__init__()
        self.tp = e3nn.o3.TensorSquare(irreps_input, normalization="component")

        irreps_square = self.tp.irreps_out
        irreps_square = irreps_square.sort().irreps.simplify()
        self.irreps_out = e3nn.o3.Irreps(
            "".join([f"{n_channels}x{irreps.ir}+" for irreps in irreps_square])[:-1]
        )
        self.linear_up = o3.Linear(
            self.tp.irreps_out,  # do not use irreps_square as the output of TensorSquare is not simplified
            self.irreps_out,
            internal_weights=True,
            shared_weights=True,
        )

    def forward(self, x):
        return self.linear_up(self.tp(x))


class SquareAndEmbed(torch.nn.Module):
    def __init__(
        self,
        irreps_input,
        irreps_hidden,
        irreps_edge_attr,
        irreps_node_attr,
        avg_num_neighbors,
    ) -> None:
        super().__init__()
        self.tp = e3nn.o3.TensorSquare(irreps_input, normalization="component")

        self.gnn = MACE_layer(
            max_ell=irreps_edge_attr.num_irreps - 1,
            correlation=2,
            n_dims_in=irreps_node_attr.num_irreps,
            hidden_irreps=irreps_hidden,
            node_feats_irreps=irreps_input,
            edge_feats_irreps=o3.Irreps(f"{self.radial_embedding.out_dim}x0e"),
            avg_num_neighbors=avg_num_neighbors,
        )
        self.irreps_out = self.tp.irreps_out

    def forward(self, x):
        return self.tp(x)


class SquareConvolution(torch.nn.Module):
    def __init__(self, irreps_input, irreps_hidden, max_radius) -> None:
        super().__init__()

        self.tp = e3nn.o3.FullTensorProduct(irreps_input, irreps_input)
        self.projection = e3nn.o3.Linear(self.tp.irreps_out, irreps_hidden)
        self.irreps_out = self.projection.irreps_out

    def forward(self, x):
        x = x["mo_embeddings"]
        # (n_batch,n_mo,n_atom,n_f)
        x_squared = self.tp(x[:, :, :, None], x[:, :, None])
        # (n_batch,n_mo,n_atom,n_atom,n_f)

        mask = torch.ones_like(x_squared)
        # Create a 2D identity matrix
        identity_matrix = torch.eye(mask.shape[2], dtype=torch.long, device=mask.device)
        # Unsqueeze to add a new dimension for batch and the last dimension
        identity_matrix = (
            identity_matrix.unsqueeze(0).unsqueeze(1).unsqueeze(4).expand_as(mask)
        )
        # Set the diagonal elements of the mask tensor to zero
        mask = (
            identity_matrix + (mask - identity_matrix) * 0.25
        )  # this part just means that we weight self interaction higher, but in general should just be replaced by NN predicted weights conditioned on distance as in normal convolution
        x_squared = (x_squared * mask).sum(-2)
        x_squared = self.projection(x_squared)
        return x_squared


class BiConvolution(torch.nn.Module):
    r"""equivariant convolution

    Parameters
    ----------
    irreps_in : `e3nn.o3.Irreps`
        representation of the input node features

    irreps_node_attr : `e3nn.o3.Irreps`
        representation of the node attributes

    irreps_edge_attr : `e3nn.o3.Irreps`
        representation of the edge attributes

    irreps_out : `e3nn.o3.Irreps` or None
        representation of the output node features

    number_of_edge_features : int
        number of scalar (0e) features of the edge used to feed the FC network

    radial_layers : int
        number of hidden layers in the radial fully connected network

    radial_neurons : int
        number of neurons in the hidden layers of the radial fully connected network

    num_neighbors : float
        typical number of nodes convolved over
    """

    def __init__(
        self,
        irreps_feat1,
        irreps_feat2,
        irreps_edge_attr,
        number_of_length_embedding_features,
        number_of_invariants,
        radial_layers,
        radial_neurons,
        irreps_out=None,
    ) -> None:
        super().__init__()
        self.irreps_feat1 = o3.Irreps(irreps_feat1)
        self.irreps_feat2 = o3.Irreps(irreps_feat2)
        self.irreps_edge_attr = o3.Irreps(irreps_edge_attr)
        self.irreps_out = (
            o3.Irreps(irreps_out) if irreps_out is not None else irreps_feat1
        )

        self.fc_length = FullyConnectedNet(
            [number_of_length_embedding_features]
            + radial_layers * [radial_neurons]
            + [radial_neurons],
            torch.nn.functional.silu,
        )
        self.fc_invariants = FullyConnectedNet(
            [number_of_invariants]
            + radial_layers * [radial_neurons]
            + [radial_neurons],
            torch.nn.functional.silu,
        )

        irreps_mid_message, instructions = get_mid_and_instructions(
            self.irreps_feat1, self.irreps_edge_attr, self.irreps_feat1
        )
        self.tp_sender_edge = TensorProduct(
            self.irreps_feat1,
            self.irreps_edge_attr,
            irreps_mid_message,
            instructions,
            internal_weights=False,
            shared_weights=False,
        )

        self.fc_combination = FullyConnectedNet(
            [radial_neurons]
            + radial_layers * [radial_neurons]
            + [self.tp_sender_edge.weight_numel],
            torch.nn.functional.silu,
        )

        irreps_mid, instructions = get_mid_and_instructions(
            self.irreps_feat2, irreps_mid_message, self.irreps_out
        )
        self.tp_message_receiver = TensorProduct(
            self.irreps_feat2,
            irreps_mid_message,
            irreps_mid,
            instructions,
            internal_weights=True,
            shared_weights=True,
        )

        self.lin_out = e3nn.o3.Linear(
            self.tp_message_receiver.irreps_out, self.irreps_out
        )

    def forward(
        self,
        node_feat1,
        node_feat2,
        node_attr,
        edge_src,
        edge_dst,
        edge_attr,
        edge_length_embedded,
        edge_features,
    ) -> torch.Tensor:
        weight_length = self.fc_length(edge_length_embedded)
        weight_invariants = self.fc_invariants(edge_features)
        weight_combination = self.fc_combination(
            weight_length * torch.sigmoid(weight_invariants) * 2
        )
        weight_combination = (
            weight_combination / weight_combination.std(-1, keepdim=True) ** 2
        )

        message = self.tp_sender_edge(node_feat1, edge_attr, weight_combination)
        node_feat_tp_message = self.tp_message_receiver(node_feat2, message)
        normalization = scatter(torch.ones_like(edge_dst), edge_dst, dim=0).sqrt()[
            ..., None
        ]
        node_feat2 = (
            scatter(node_feat_tp_message, edge_dst, dim=0, reduce="sum") / normalization
        )
        out = self.lin_out(node_feat2)

        return out


class SimpleBignn(torch.nn.Module):
    r"""equivariant neural network

    Parameters
    ----------
    irreps_in : `e3nn.o3.Irreps` or None
        representation of the input features
        can be set to ``None`` if nodes don't have input features

    irreps_hidden : `e3nn.o3.Irreps`
        representation of the hidden features

    irreps_out : `e3nn.o3.Irreps`
        representation of the output features

    irreps_node_attr : `e3nn.o3.Irreps` or None
        representation of the nodes attributes
        can be set to ``None`` if nodes don't have attributes

    irreps_edge_attr : `e3nn.o3.Irreps`
        representation of the edge attributes
        the edge attributes are :math:`h(r) Y(\vec r / r)`
        where :math:`h` is a smooth function that goes to zero at ``max_radius``
        and :math:`Y` are the spherical harmonics polynomials

    layers : int
        number of gates (non linearities)

    max_radius : float
        maximum radius for the convolution

    number_of_basis : int
        number of basis on which the edge length are projected

    radial_layers : int
        number of hidden layers in the radial fully connected network

    radial_neurons : int
        number of neurons in the hidden layers of the radial fully connected network

    num_neighbors : float
        typical number of nodes at a distance ``max_radius``

    num_nodes : float
        typical number of nodes in a graph
    """

    def __init__(
        self,
        irreps_in,
        irreps_hidden,
        sh_max_l,
        max_radius,
        number_of_basis,
        radial_layers,
        radial_neurons,
        use_invariant_conditioning=True,
        irreps_out=None,
        extra_invariant_d=0,
    ) -> None:
        super().__init__()
        self.max_radius = max_radius
        self.number_of_basis = number_of_basis
        self.use_invariant_conditioning = use_invariant_conditioning

        self.irreps_in = o3.Irreps(irreps_in)
        self.irreps_hidden = o3.Irreps(irreps_hidden)
        self.irreps_out = o3.Irreps(irreps_out) if irreps_out is not None else irreps_in
        self.irreps_edge_attr = e3nn.o3.Irreps(
            "+".join(f"{l}{'e' if l % 2 == 0 else 'o'}" for l in range(sh_max_l + 1))
        )  # spherical harmoincs

        self.invariant_extractor = e3nn.o3.ElementwiseTensorProduct(
            self.irreps_in, self.irreps_in, ("0e",)
        )

        self.conv = BiConvolution(
            irreps_in,
            irreps_in,
            self.irreps_edge_attr,
            self.number_of_basis,
            self.invariant_extractor.irreps_out.num_irreps
            + 2 * len(element_to_index)
            + 2 * extra_invariant_d,  # invariants + atomic number receiver and sender
            radial_layers,
            radial_neurons,
            irreps_out=self.irreps_out,
        )
        self.irreps_out = self.conv.irreps_out

    def forward(
        self, mo_data1, mo_data2, geo_data, invariant_data1=None, invariant_data2=None
    ) -> torch.Tensor:
        """evaluate the network

        Parameters
        ----------
        data : `torch_geometric.data.Data` or dict
            data object containing
            - ``pos`` the position of the nodes (atoms)
            - ``x`` the input features of the nodes, optional
            - ``z`` the attributes of the nodes, for instance the atom type, optional
            - ``batch`` the graph to which the node belong, optional
        """
        edge_src = geo_data["edge_index_loop"][0]
        edge_dst = geo_data["edge_index_loop"][1]

        edge_attr = o3.spherical_harmonics(
            self.irreps_edge_attr,
            geo_data["vector_loop"],
            True,
            normalization="component",
        )
        edge_length_embedded = soft_one_hot_linspace(
            x=geo_data["length_loop"].squeeze(-1),
            start=-1.0,
            end=self.max_radius,
            number=self.number_of_basis,
            basis="bessel",
            cutoff=False,
        )

        b = mo_data1.shape[0]
        nmo = mo_data1.shape[1]
        geo = mo_data1.shape[2]
        mo_data1_src = einops.rearrange(mo_data1, "b nmo geo f -> (b nmo geo) f")[
            edge_src
        ]
        mo_data2_dst = einops.rearrange(mo_data2, "b nmo geo f -> (b nmo geo) f")[
            edge_dst
        ]
        if self.use_invariant_conditioning:
            invariants = self.invariant_extractor(mo_data1_src, mo_data2_dst)
            edge_features = torch.cat(
                [geo_data["z"][edge_src], geo_data["z"][edge_dst], invariants], dim=1
            )
        else:
            edge_features = torch.cat(
                [geo_data["z"][edge_src], geo_data["z"][edge_dst]], dim=1
            )
        if invariant_data1 is not None:
            invariant_data1 = einops.rearrange(
                invariant_data1, "b nmo geo f -> (b nmo geo) f"
            )[edge_src]
            invariant_data2 = einops.rearrange(
                invariant_data2, "b nmo geo f -> (b nmo geo) f"
            )[edge_dst]
            edge_features = torch.cat(
                [edge_features, invariant_data1, invariant_data2], dim=1
            )

        x = self.conv(
            mo_data1_src,
            mo_data2_dst,
            geo_data["z"],
            edge_src,
            edge_dst,
            edge_attr,
            edge_length_embedded,
            edge_features,
        )

        x = einops.rearrange(x, "(b nmo geo) f -> b nmo geo f", b=b, nmo=nmo, geo=geo)
        return x


class TensorSquareConv(torch.nn.Module):
    def __init__(
        self,
        irreps_in,
        irreps_out,
        sh_max_l,
        max_radius,
        number_of_basis,
        radial_layers,
        radial_neurons,
        normalize_mos=True,
        use_norms=False,
    ):
        super().__init__()

        self.normalize_mos = normalize_mos
        self.norm_extractor = e3nn.o3.ElementwiseTensorProduct(
            irreps_in, irreps_in, ("0e",)
        )
        self.use_norms = use_norms
        if use_norms:
            norm_d = self.norm_extractor.irreps_out.num_irreps
        else:
            norm_d = 0

        self.bignn = SimpleBignn(
            irreps_in=irreps_in,
            irreps_hidden=irreps_in,
            irreps_out=irreps_out,
            sh_max_l=sh_max_l,
            max_radius=max_radius,
            number_of_basis=number_of_basis,
            radial_layers=radial_layers,
            radial_neurons=radial_neurons,
            extra_invariant_d=norm_d,
        )
        self.irreps_out = self.bignn.irreps_out

    def forward(self, mo_data, geo_data):

        if self.normalize_mos:
            mo_data = (
                mo_data
                / torch.linalg.norm(
                    mo_data.reshape(mo_data.shape[0], mo_data.shape[1], -1),
                    dim=-1,
                    keepdim=True,
                )[..., None]
            )

        norm = self.norm_extractor(mo_data, mo_data) if self.use_norms else None

        return self.bignn(
            mo_data, mo_data, geo_data, invariant_data1=norm, invariant_data2=norm
        )
