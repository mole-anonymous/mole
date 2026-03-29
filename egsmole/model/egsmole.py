import e3nn
import torch
from egsmole.utils.hf_utils import element_to_index, get_max_n_per_l_for_basis, int_to_p


class Egsmole(torch.nn.Module):
    def __init__(
        self,
        basis_set,
        irreps_hidden,
        irreps_edge_attr,
        n_layers,
        embedding_cfg,
        transformer_block_cfg,
        projection_cfg,
        t1_readout_cfg,
        t2_readout_cfg,
        irreps_node_attr=None,
        up_to_element="O",
        max_radius=4.0,
        avg_num_neighbors=5,
    ):
        super().__init__()

        self.max_n_per_l = get_max_n_per_l_for_basis(
            basis_set, up_to_element=up_to_element
        )
        self.irreps_input = e3nn.o3.Irreps(
            (
                "".join(
                    [
                        f"{m}x{l}{int_to_p[(-1) ** l]}+"
                        for l, m in enumerate(self.max_n_per_l.values())
                    ]
                )
            )[:-1]
        ).simplify()
        self.irreps_hidden = e3nn.o3.Irreps(irreps_hidden)
        self.irreps_node_attr = (
            e3nn.o3.Irreps(f"{len(element_to_index)}x0e")
            if irreps_node_attr is None
            else e3nn.o3.Irreps(irreps_node_attr)
        )
        self.irreps_edge_attr = e3nn.o3.Irreps(irreps_edge_attr)
        self.n_layers = n_layers
        self.max_radius = max_radius
        self.avg_num_neighbors = avg_num_neighbors
        self.embedding = embedding_cfg(
            self.irreps_input,
            self.irreps_hidden,
            max_radius=self.max_radius,
            avg_num_neighbors=self.avg_num_neighbors,
        )
        self.hidden_layout = getattr(self.embedding, "output_layout", "mul_ir")

        self.layers = torch.nn.ModuleList()
        for i in range(self.n_layers):
            self.layers.append(
                transformer_block_cfg(  # SizeExtensiveEquivariantTransformerBlock
                    irreps_input=(
                        self.embedding.irreps_out if i == 0 else self.irreps_hidden
                    ),
                    irreps_hidden=self.irreps_hidden,
                    irreps_node_attr=self.irreps_node_attr,
                    irreps_edge_attr=self.irreps_edge_attr,
                    max_radius=self.max_radius,
                    avg_num_neighbors=self.avg_num_neighbors,
                    layout=self.hidden_layout,
                )
            )

        self.projection = projection_cfg(
            irreps_input=self.irreps_hidden,
            irreps_mo=self.irreps_input,
            irreps_hidden=self.irreps_hidden,
            irreps_out=self.irreps_hidden,
            irreps_node_attr=self.irreps_node_attr,
            max_radius=self.max_radius,
            avg_num_neighbors=self.avg_num_neighbors,
        )

        self.t1_readout = t1_readout_cfg(
            irreps_input=self.irreps_hidden,
        )

        self.t2_readout = t2_readout_cfg(
            irreps_input=self.irreps_hidden,
            input_layout=self.hidden_layout,
        )

        # self.t2_readout = torch.compile(self.t2_readout, dynamic=True)

    def forward(self, x):
        x["x"] = self.embedding(x)
        for layer in self.layers:
            x["x"] = layer(x)
        x["x"] = self.projection(x)
        t1 = self.t1_readout(x)
        t2 = self.t2_readout(x)
        return t1, t2
