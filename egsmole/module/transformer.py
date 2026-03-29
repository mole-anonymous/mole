import einops
import torch.nn as nn
from e3nn import o3


class SizeExtensiveEquivariantTransformerBlock(nn.Module):
    def __init__(
        self,
        irreps_input,
        irreps_hidden,
        irreps_node_attr,
        irreps_edge_attr,
        norm_cfg,
        attention_cfg,
        radial_embedding_cfg,
        gnn_cfg,
        max_radius,
        avg_num_neighbors,
        skip_connection,
        layout="mul_ir",
    ):
        """
        Args:
            irreps_input: Irreps of input data
            irreps_hidden: Irreps of hidden data
            n_heads: Number of heads

        A transformer block that uses the SizeExtensiveEquivariantAttention module to update the mo embeddings.

        """
        super().__init__()

        self.irreps_hidden = o3.Irreps(irreps_hidden)
        self.layout = layout

        self.skip_connection = skip_connection
        self.norm1 = norm_cfg(irreps_input)
        self.norm2 = norm_cfg(irreps_input)
        self.norm1.layout = self.layout
        self.norm2.layout = self.layout
        self.attention = attention_cfg(irreps_input=irreps_input)

        self.radial_embedding = radial_embedding_cfg(r_max=max_radius)

        self.gnn = gnn_cfg(
            max_ell=irreps_edge_attr.num_irreps - 1,
            n_dims_in=irreps_node_attr.num_irreps,
            hidden_irreps=str(irreps_hidden),
            node_feats_irreps=str(irreps_input),
            edge_feats_irreps=str(o3.Irreps(f"{self.radial_embedding.out_dim}x0e")),
            avg_num_neighbors=avg_num_neighbors,
        )

    def forward(self, x):
        n_batch, n_mos, n_atoms, n_features = x["x"].shape

        if self.skip_connection:
            x0 = x["x"]

        x["x"] = self.attention(x["x"])

        if self.skip_connection:
            x["x"] = x["x"] + x0
            x0 = x["x"]

        x["x"] = self.norm1(x["x"])

        node_feats = einops.rearrange(
            x["x"], "n_batch n_mos n_atoms n_hidden -> (n_batch n_mos n_atoms) n_hidden"
        )
        edge_feats = self.radial_embedding(x["geo_data"]["length"] + 1e-8)

        output_node_feats = self.gnn(
            vectors=x["geo_data"]["vector"],
            node_feats=node_feats,
            node_attrs=x["geo_data"]["one_hot"],
            edge_feats=edge_feats,
            edge_index=x["geo_data"]["edge_index"],
        )
        x["x"] = einops.rearrange(
            output_node_feats,
            "(n_batch n_mos n_atoms) n_hidden -> n_batch n_mos n_atoms n_hidden",
            n_batch=n_batch,
            n_mos=n_mos,
            n_atoms=n_atoms,
            n_hidden=self.irreps_hidden.dim,
        )

        if self.skip_connection:
            x["x"] = x["x"] + x0

        x["x"] = self.norm2(x["x"])

        return x["x"]
