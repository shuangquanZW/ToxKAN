import torch
from torch import nn, Tensor

from model.FourierKAN import FourierKANLayer, GraphFourierKANLayer


class NodeStateActivateLayer(nn.Module):

    def __init__(self) -> None:
        super().__init__()
        self.get_node_state = nn.LazyLinear(1)

    def forward(self, x: Tensor) -> Tensor:
        return self.get_node_state(x).squeeze(-1)


class ToxKANLayer(nn.Module):

    def __init__(
        self,
        num_go: int,
        num_ke: int,
        num_neurals: int = 2,
        grid_size: int = 2,
        bias: bool = True,
        aggregation: str = "mean",
        mode: str = "standard",
        num_labels: int = 1,
    ) -> None:
        super().__init__()
        self.num_labels = num_labels
        # node
        self.gene_layer = nn.Sequential(
            nn.Linear(1, num_neurals),
            nn.Tanh(),
            nn.LazyBatchNorm1d(),
        )
        self.gene_state = NodeStateActivateLayer()
        self.go_encode_layer = NodeStateActivateLayer()
        self.go_decode_layer = nn.Sequential(
            nn.Linear(1, num_neurals),
            nn.Tanh(),
        )
        self.go_state = NodeStateActivateLayer()
        self.ke_layer = NodeStateActivateLayer()
        self.ke_state = NodeStateActivateLayer()
        # aop
        self.gene2go = GraphFourierKANLayer(
            num_neurals, num_neurals, num_go, grid_size, bias, aggregation, mode
        )
        self.go2ke = GraphFourierKANLayer(
            num_neurals, num_neurals, num_ke, grid_size, bias, aggregation, mode
        )
        self.ke2ke = nn.ModuleList()
        for _ in range(2):
            self.ke2ke.append(
                GraphFourierKANLayer(
                    num_neurals, num_neurals, num_ke, grid_size, bias, aggregation, mode
                )
            )
        # concat
        self.bio = nn.ModuleList()
        self.bio.append(nn.LazyLinear(32))
        self.bio.append(FourierKANLayer(32, 16, grid_size, bias))
        self.drug = nn.ModuleList()
        self.drug.append(nn.LazyLinear(32))
        self.drug.append(FourierKANLayer(32, 16, grid_size, bias))
        # predictor
        self.state_predictor = nn.LazyLinear(num_labels)
        self.predictor = FourierKANLayer(32, num_labels, grid_size, bias)

    def _encode_aop(
        self,
        gene: Tensor,
        gene_go: Tensor,
        go_ke: Tensor,
        ke_ke: Tensor,
        decode_go: bool = True,
    ) -> tuple[Tensor, Tensor]:
        assert gene.dim() == 2, "The dim of Tensor gene is not 2!"
        gene = self.gene_layer(gene.unsqueeze(-1))
        gene_state = self.gene_state(gene)

        go = self.gene2go(gene, gene_go)
        if decode_go:
            go = self.go_encode_layer(go)
            go = self.go_decode_layer(go.unsqueeze(-1))
        go_state = self.go_state(go)

        ke = self.go2ke(go, go_ke)
        for layer in self.ke2ke:
            ke = layer(ke, ke_ke)
        ke_state = self.ke_state(ke)
        ke = self.ke_layer(ke)

        state = torch.cat([gene_state, go_state, ke_state], dim=-1)  # type: ignore
        return state, ke

    def _combine(self, ke: Tensor, tissue: Tensor, compound: Tensor) -> Tensor:
        bio_pred = ke[:, tissue]
        for layer in self.bio:
            bio_pred = layer(bio_pred)
        drug_pred = compound
        for layer in self.drug:
            drug_pred = layer(drug_pred)
        return torch.cat([bio_pred, drug_pred], dim=-1)

    def forward(
        self,
        gene: Tensor,
        gene_go: Tensor,
        go_ke: Tensor,
        ke_ke: Tensor,
        tissue: Tensor,
        compound: Tensor,
    ) -> tuple[Tensor, Tensor]:
        state, ke = self._encode_aop(gene, gene_go, go_ke, ke_ke)
        pred = self.predictor(self._combine(ke, tissue, compound))
        return pred, self.state_predictor(state)

    def get_states(
        self,
        gene: Tensor,
        gene_go: Tensor,
        go_ke: Tensor,
        ke_ke: Tensor,
        tissue: Tensor,
        compound: Tensor,
    ) -> tuple[Tensor, Tensor]:
        state, ke = self._encode_aop(gene, gene_go, go_ke, ke_ke)
        pred = self.predictor(self._combine(ke, tissue, compound))
        return pred, state

    def get_embedding(
        self,
        gene: Tensor,
        gene_go: Tensor,
        go_ke: Tensor,
        ke_ke: Tensor,
        tissue: Tensor,
        compound: Tensor,
    ) -> Tensor:
        state, ke = self._encode_aop(gene, gene_go, go_ke, ke_ke, decode_go=False)
        _ = self.state_predictor(state)
        return self._combine(ke, tissue, compound)
