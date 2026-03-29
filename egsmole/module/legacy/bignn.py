"""model with self-interactions and gates

Exact equivariance to :math:`E(3)`

version of february 2021
"""

import math
from typing import Dict, Union

import e3nn
import einops
import torch
from e3nn import o3
from e3nn.math import soft_one_hot_linspace
from e3nn.nn import ExtractIr, FullyConnectedNet
from e3nn.o3 import FullyConnectedTensorProduct, TensorProduct
from e3nn.util.jit import compile_mode
from torch_geometric.data import Data
from torch_scatter import scatter

from egsmole.module.layer_normalization import SeparableEquivariantLayerNorm
from egsmole.utils.hf_utils import element_to_index
from egsmole.utils.irrep_utils import get_mid_and_instructions


def smooth_cutoff(x):
    u = 2 * (x - 1)
    y = (math.pi * u).cos().neg().add(1).div(2)
    y[u > 0] = 0
    y[u < -1] = 1
    return y


@compile_mode("script")
class Convolution(torch.nn.Module):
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
        irreps_node_attr,
        irreps_edge_attr,
        irreps_hidden,
        irreps_out,
        number_of_edge_features,
        radial_layers,
        radial_neurons,
        num_neighbors,
        commutative=True,
    ) -> None:
        super().__init__()
        self.irreps_feat1 = o3.Irreps(irreps_feat1)
        self.irreps_feat2 = o3.Irreps(irreps_feat2)
        self.irreps_node_attr = o3.Irreps(irreps_node_attr)
        self.irreps_edge_attr = o3.Irreps(irreps_edge_attr)
        self.irreps_hidden = o3.Irreps(irreps_hidden)
        self.irreps_out = o3.Irreps(irreps_out)
        self.num_neighbors = num_neighbors
        self.commutative = commutative

        # self.sc1 = FullyConnectedTensorProduct(self.irreps_feat1, self.irreps_node_attr, self.irreps_out)
        # self.sc2 = FullyConnectedTensorProduct(self.irreps_feat2, self.irreps_node_attr, self.irreps_out)
        self.lin11 = FullyConnectedTensorProduct(
            self.irreps_feat1, self.irreps_node_attr, self.irreps_feat1
        )
        self.lin12 = FullyConnectedTensorProduct(
            self.irreps_feat2, self.irreps_node_attr, self.irreps_feat2
        )

        irreps_mid2, instructions2 = get_mid_and_instructions(
            self.irreps_feat2, self.irreps_edge_attr, self.irreps_hidden
        )
        self.tp12 = TensorProduct(
            self.irreps_feat2,
            self.irreps_edge_attr,
            irreps_mid2,
            instructions2,
            internal_weights=False,
            shared_weights=False,
        )
        self.fc2 = FullyConnectedNet(
            [number_of_edge_features]
            + radial_layers * [radial_neurons]
            + [self.tp12.weight_numel],
            torch.nn.functional.silu,
        )
        self.tp21 = FullyConnectedTensorProduct(
            irreps_mid2, self.irreps_feat1, self.irreps_hidden
        )
        self.lin21 = FullyConnectedTensorProduct(
            self.irreps_hidden, self.irreps_node_attr, self.irreps_out
        )

        if self.commutative:
            irreps_mid1, instructions1 = get_mid_and_instructions(
                self.irreps_feat1, self.irreps_edge_attr, self.irreps_hidden
            )
            self.tp11 = TensorProduct(
                self.irreps_feat1,
                self.irreps_edge_attr,
                irreps_mid1,
                instructions1,
                internal_weights=False,
                shared_weights=False,
            )
            self.fc1 = FullyConnectedNet(
                [number_of_edge_features]
                + radial_layers * [radial_neurons]
                + [self.tp11.weight_numel],
                torch.nn.functional.silu,
            )
            self.tp22 = FullyConnectedTensorProduct(
                irreps_mid1, self.irreps_feat2, self.irreps_hidden
            )
            self.lin22 = FullyConnectedTensorProduct(
                self.irreps_hidden, self.irreps_node_attr, self.irreps_out
            )

    def forward(
        self,
        node_feat1,
        node_feat2,
        node_attr,
        edge_src,
        edge_dst,
        edge_attr,
        edge_features,
    ) -> torch.Tensor:
        weight2 = self.fc2(edge_features)

        # s1 = self.sc1(node_feat1, node_attr)
        # s2 = self.sc2(node_feat2, node_attr)
        node_feat1 = self.lin11(node_feat1, node_attr)
        node_feat2 = self.lin12(node_feat2, node_attr)

        edge_feat2 = self.tp12(node_feat2[edge_src], edge_attr, weight2)
        edge_feat_mix1 = self.tp21(edge_feat2, node_feat1[edge_dst])
        node_feat1_2 = scatter(
            edge_feat_mix1, edge_dst, dim=0, dim_size=node_feat1.shape[0]
        ).div(self.num_neighbors**0.5)
        node_feat1_3 = self.lin21(node_feat1_2, node_attr)

        # node_feat1 = self.c_s * s1 + self.c_x1 * node_feat1
        # node_feat2 = self.c_s * s2 + self.c_x2 * node_feat2

        node_feat = node_feat1_3

        if self.commutative:
            weight1 = self.fc1(edge_features)

            edge_feat1 = self.tp11(node_feat1[edge_src], edge_attr, weight1)
            edge_feat_mix2 = self.tp22(edge_feat1, node_feat2[edge_dst])
            node_feat2_2 = scatter(
                edge_feat_mix2, edge_dst, dim=0, dim_size=node_feat2.shape[0]
            ).div(self.num_neighbors**0.5)
            node_feat2_3 = self.lin22(node_feat2_2, node_attr)

            node_feat = 0.5 * (node_feat1_3 + node_feat2_3)

        return node_feat


class Bignn(torch.nn.Module):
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
        irreps_in1,
        irreps_in2,
        irreps_hidden,
        irreps_out,
        irreps_node_attr,
        irreps_edge_attr,
        n_gnnlayers,
        max_radius,
        number_of_basis,
        radial_layers,
        radial_neurons,
        num_neighbors,
        # reduce_output=True,
        commutative=True,
        norm_cfg=None,
    ) -> None:
        super().__init__()
        self.max_radius = max_radius
        self.number_of_basis = number_of_basis
        self.num_neighbors = num_neighbors
        # self.reduce_output = reduce_output
        self.commutative = commutative

        self.irreps_in1 = o3.Irreps(irreps_in1)
        self.irreps_in2 = o3.Irreps(irreps_in2)
        self.irreps_hidden = o3.Irreps(irreps_hidden)
        self.irreps_out = o3.Irreps(irreps_out)
        self.irreps_node_attr = (
            o3.Irreps(irreps_node_attr)
            if irreps_node_attr is not None
            else o3.Irreps("0e")
        )
        self.irreps_edge_attr = o3.Irreps(irreps_edge_attr)

        self.ext_z = ExtractIr(self.irreps_node_attr, "0e")
        number_of_edge_features = number_of_basis + 2 * self.irreps_node_attr.count(
            "0e"
        )

        self.layers = torch.nn.ModuleList()
        for i in range(n_gnnlayers):
            conv = Convolution(
                irreps_in1,
                irreps_in2,
                self.irreps_node_attr,
                self.irreps_edge_attr,
                self.irreps_hidden,
                self.irreps_out if i == (n_gnnlayers - 1) else self.irreps_hidden,
                number_of_edge_features,
                radial_layers,
                radial_neurons,
                num_neighbors,
                self.commutative,
            )
            self.layers.append(conv)

        # self.norm = norm_cfg(self.irreps_hidden)

    def forward(
        self, data: Union[Data, Dict[str, torch.Tensor]], node_feat2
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
        edge_src = data["edge_index_loop"][0]
        edge_dst = data["edge_index_loop"][1]

        edge_sh = o3.spherical_harmonics(
            self.irreps_edge_attr, data["vector_loop"], True, normalization="component"
        )
        edge_length_embedded = soft_one_hot_linspace(
            x=data["length_loop"].squeeze(-1),
            start=0.0,
            end=self.max_radius,
            number=self.number_of_basis,
            basis="gaussian",
            cutoff=False,
        ).mul(self.number_of_basis**0.5)
        edge_attr = (
            smooth_cutoff(data["length_loop"].squeeze(-1) / self.max_radius)[:, None]
            * edge_sh
        )

        scalar_z = self.ext_z(data["z"])
        edge_features = torch.cat(
            [edge_length_embedded, scalar_z[edge_src], scalar_z[edge_dst]], dim=1
        )

        for lay in self.layers:
            data["x"] = lay(
                data["x"],
                node_feat2,
                data["z"],
                edge_src,
                edge_dst,
                edge_attr,
                edge_features,
            )

        return data["x"]


class Bignn_Eq_Layer(torch.nn.Module):
    def __init__(
        self,
        irreps_input,
        irreps_mo,
        irreps_hidden,
        irreps_out,
        irreps_node_attr,
        sh_max_l,
        max_radius,
        number_of_basis,
        radial_layers,
        radial_neurons,
        avg_num_neighbors,
        normalize=False,
        norm_cfg=None,
    ):
        super().__init__()

        self.irreps_input = irreps_input
        self.irreps_mo = irreps_mo
        self.irreps_hidden = irreps_hidden
        self.irreps_out = irreps_out
        self.irreps_node_attr = irreps_node_attr
        self.irreps_edge_attr = e3nn.o3.Irreps(
            "+".join(f"{l}{'e' if l % 2 == 0 else 'o'}" for l in range(sh_max_l + 1))
        )  # spherical harmoincs
        self.normalize = normalize

        self.norm1 = norm_cfg(self.irreps_input)

        self.bignn = Bignn(
            self.irreps_input,
            self.irreps_mo,
            self.irreps_hidden,
            self.irreps_out,
            self.irreps_node_attr,
            self.irreps_edge_attr,
            n_gnnlayers=1,
            max_radius=max_radius,
            number_of_basis=number_of_basis,
            radial_layers=radial_layers,
            radial_neurons=radial_neurons,
            num_neighbors=avg_num_neighbors,
            commutative=True,
            norm_cfg=norm_cfg,
        )

        self.norm2 = norm_cfg(self.irreps_hidden)

    def forward(self, x):
        n_batch, n_mos, n_atoms, n_features = x["x"].shape
        x["x"] = self.norm1(x["x"])

        x["geo_data"]["x"] = einops.rearrange(
            x["x"], "n_batch n_mos n_atoms n_hidden -> (n_batch n_mos n_atoms) n_hidden"
        )
        geo_mo_embeddings = einops.rearrange(
            x["mo_embeddings"],
            "n_batch n_mos n_atoms n_hidden -> (n_batch n_mos n_atoms) n_hidden",
        )

        x_update = self.bignn(x["geo_data"], geo_mo_embeddings)
        x["x"] = einops.rearrange(
            x_update,
            "(n_batch n_mos n_atoms) n_hidden -> n_batch n_mos n_atoms n_hidden",
            n_batch=n_batch,
            n_mos=n_mos,
            n_atoms=n_atoms,
        )

        x["x"] = self.norm2(x["x"])
        return x["x"]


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
        avg_num_neighbors=None,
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

        self.avg_num_neighbors = avg_num_neighbors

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
        # normalization = scatter(torch.ones_like(edge_dst), edge_dst, dim=0).sqrt()[
        #     ..., None
        # ]
        node_feat2 = (
            scatter(node_feat_tp_message, edge_dst, dim=0, reduce="sum")
            / self.avg_num_neighbors  # normalization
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
        irreps_in_1,
        irreps_in_2,
        irreps_hidden,
        sh_max_l,
        max_radius,
        number_of_basis,
        radial_layers,
        radial_neurons,
        use_invariant_conditioning=True,
        irreps_out=None,
        extra_invariant_d=0,
        avg_num_neighbors=None,
    ) -> None:
        super().__init__()
        self.max_radius = max_radius
        self.number_of_basis = number_of_basis
        self.use_invariant_conditioning = use_invariant_conditioning

        self.irreps_in_1 = o3.Irreps(irreps_in_1)
        self.irreps_in_2 = o3.Irreps(irreps_in_2)
        self.irreps_hidden = o3.Irreps(irreps_hidden)
        self.irreps_out = (
            o3.Irreps(irreps_out) if irreps_out is not None else irreps_in_1
        )
        self.irreps_edge_attr = e3nn.o3.Irreps(
            "+".join(f"{l}{'e' if l % 2 == 0 else 'o'}" for l in range(sh_max_l + 1))
        )  # spherical harmoincs

        self.invariant_extractor = e3nn.o3.ElementwiseTensorProduct(
            self.irreps_in_1, self.irreps_in_2, ("0e",)
        )

        self.conv = BiConvolution(
            irreps_in_1,
            irreps_in_2,
            self.irreps_edge_attr,
            self.number_of_basis,
            self.invariant_extractor.irreps_out.num_irreps
            + 2 * len(element_to_index)
            + 2 * extra_invariant_d,  # invariants + atomic number receiver and sender
            radial_layers,
            radial_neurons,
            irreps_out=self.irreps_out,
            avg_num_neighbors=avg_num_neighbors,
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
        )  # doesnt need smooth cutoff function as bessel already goes to zero at max_radius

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


@compile_mode("script")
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
        avg_num_neighbors,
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
            irreps_in_1=irreps_in,
            irreps_in_2=irreps_in,
            irreps_hidden=irreps_in,
            irreps_out=irreps_out,
            sh_max_l=sh_max_l,
            max_radius=max_radius,
            number_of_basis=number_of_basis,
            radial_layers=radial_layers,
            radial_neurons=radial_neurons,
            extra_invariant_d=norm_d,
            avg_num_neighbors=avg_num_neighbors,
        )
        self.irreps_out = self.bignn.irreps_out

    def forward(self, data):
        mo_data, geo_data = data["mo_embeddings"], data["geo_data"]

        norm = self.norm_extractor(mo_data, mo_data) if self.use_norms else None

        if self.normalize_mos:
            mo_data = (
                mo_data
                / torch.linalg.norm(
                    mo_data.reshape(mo_data.shape[0], mo_data.shape[1], -1),
                    dim=-1,
                    keepdim=True,
                )[..., None]
            )

        return self.bignn(
            mo_data, mo_data, geo_data, invariant_data1=norm, invariant_data2=norm
        )


@compile_mode("script")
class TensorInteraction(torch.nn.Module):
    def __init__(
        self,
        irreps_input,
        irreps_mo,
        irreps_hidden,
        irreps_out,
        irreps_node_attr,
        sh_max_l,
        max_radius,
        number_of_basis,
        radial_layers,
        radial_neurons,
        avg_num_neighbors,
        normalize_mos=True,
        use_norms=False,
    ):
        super().__init__()

        self.normalize_mos = normalize_mos
        self.norm_extractor = e3nn.o3.ElementwiseTensorProduct(
            irreps_input, irreps_input, ("0e",)
        )
        self.use_norms = use_norms
        if use_norms:
            norm_d = self.norm_extractor.irreps_out.num_irreps
        else:
            norm_d = 0

        self.bignn = SimpleBignn(
            irreps_in_1=irreps_input,
            irreps_in_2=irreps_mo,
            irreps_hidden=irreps_input,
            irreps_out=irreps_out,
            sh_max_l=sh_max_l,
            max_radius=max_radius,
            number_of_basis=number_of_basis,
            radial_layers=radial_layers,
            radial_neurons=radial_neurons,
            extra_invariant_d=norm_d,
            avg_num_neighbors=avg_num_neighbors,
        )
        self.irreps_out = self.bignn.irreps_out

    def forward(self, data):

        features, mo_data, geo_data = data["x"], data["mo_embeddings"], data["geo_data"]

        norm = self.norm_extractor(mo_data, mo_data) if self.use_norms else None

        if self.normalize_mos:
            mo_data = (
                mo_data
                / torch.linalg.norm(
                    mo_data.reshape(mo_data.shape[0], mo_data.shape[1], -1),
                    dim=-1,
                    keepdim=True,
                )[..., None]
            )

        eq_features = self.bignn(
            features, mo_data, geo_data, invariant_data1=norm, invariant_data2=norm
        )

        return eq_features
