import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, GlobalAttention, global_max_pool


class SharedEncoder(nn.Module):
    """
    Shared-weight GNN encoder used for both WT and MT branches.
    Input node features: [one-hot(4), mut_flag, dist_decay, delta_sum, delta_max] = 8 dims
    Input edge features: [base-pair probability] = 1 dim
    """
    def __init__(self, node_in_dim=8, edge_dim=1, hidden_dim=128, heads=4, dropout=0.2):
        super().__init__()

        self.input_proj = nn.Linear(node_in_dim, hidden_dim * heads)

        self.conv1 = GATv2Conv(hidden_dim * heads, hidden_dim, heads=heads,
                               concat=True, edge_dim=edge_dim, dropout=dropout)
        self.conv2 = GATv2Conv(hidden_dim * heads, hidden_dim, heads=heads,
                               concat=True, edge_dim=edge_dim, dropout=dropout)
        self.conv3 = GATv2Conv(hidden_dim * heads, hidden_dim, heads=1,
                               concat=False, edge_dim=edge_dim, dropout=dropout)

        self.bn1 = nn.LayerNorm(hidden_dim * heads)
        self.bn2 = nn.LayerNorm(hidden_dim * heads)
        self.bn3 = nn.LayerNorm(hidden_dim)

        gate_nn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.pool_attn = GlobalAttention(gate_nn=gate_nn)
        self.out_dim = hidden_dim * 2   # attn_pool + max_pool

    def forward(self, x, edge_index, edge_attr, batch):
        if edge_attr is not None and edge_attr.dim() == 1:
            edge_attr = edge_attr.unsqueeze(-1)

        x = F.leaky_relu(self.input_proj(x))
        x = F.leaky_relu(self.bn1(self.conv1(x, edge_index, edge_attr)))
        x = F.leaky_relu(self.bn2(self.conv2(x, edge_index, edge_attr)))
        x = F.leaky_relu(self.bn3(self.conv3(x, edge_index, edge_attr)))

        return torch.cat([self.pool_attn(x, batch),
                          global_max_pool(x, batch)], dim=1)


class SiameseGAT(nn.Module):
    """
    Siamese GNN: encodes WT and MT RNA structure graphs with shared weights,
    then classifies based on their explicit comparison.

    Comparison vector: [wt_embed || mt_embed || |wt - mt| || wt * mt]
    This forces the model to learn what CHANGED, not just what is present.
    """
    def __init__(self, node_in_dim=8, edge_dim=1, hidden_dim=128,
                 graph_feat_dim=14, heads=4, dropout=0.2):
        super().__init__()

        self.encoder = SharedEncoder(node_in_dim, edge_dim, hidden_dim, heads, dropout)
        embed_dim    = self.encoder.out_dim          # hidden_dim * 2

        # [wt || mt || |diff| || product] → hidden_dim * 8
        compare_dim = embed_dim * 4

        self.feat_proj = nn.Sequential(
            nn.Linear(graph_feat_dim, 32),
            nn.LayerNorm(32),
            nn.LeakyReLU(),
            nn.Linear(32, 32),
            nn.LeakyReLU(),
        )

        total_dim = compare_dim + 32
        self.classifier = nn.Sequential(
            nn.Linear(total_dim, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        self.bp_threshold = 0.01

    def _branch_edges(self, edge_index, edge_attr, col):
        """Extract edges for one branch (WT or MT) based on probability column."""
        mask = edge_attr[:, col] > self.bp_threshold
        return edge_index[:, mask], edge_attr[mask, col:col + 1]

    def forward(self, data):
        # ── Split node features ───────────────────────────────────────────────
        # x layout: [WT_A,WT_C,WT_G,WT_U (0-3), MT_A,MT_C,MT_G,MT_U (4-7),
        #            mut_flag (8), changed (9), dist_decay (10),
        #            delta_sum (11), delta_max (12)]
        shared = [8, 10, 11, 12]   # mut_flag, dist_decay, delta_sum, delta_max
        x_wt = torch.cat([data.x[:, 0:4], data.x[:, shared]], dim=1)  # [N, 8]
        x_mt = torch.cat([data.x[:, 4:8], data.x[:, shared]], dim=1)  # [N, 8]

        # ── Split edges into WT and MT structural graphs ───────────────────────
        # edge_attr layout: [wt_prob (0), mt_prob (1), delta (2)]
        # Backbone edges (wt_prob=1.0, mt_prob=1.0) are included in both.
        wt_ei, wt_ea = self._branch_edges(data.edge_index, data.edge_attr, 0)
        mt_ei, mt_ea = self._branch_edges(data.edge_index, data.edge_attr, 1)

        # ── Encode both branches with shared weights ───────────────────────────
        wt_embed = self.encoder(x_wt, wt_ei, wt_ea, data.batch)
        mt_embed = self.encoder(x_mt, mt_ei, mt_ea, data.batch)

        # ── Siamese comparison ─────────────────────────────────────────────────
        diff    = torch.abs(wt_embed - mt_embed)
        product = wt_embed * mt_embed
        gnn_vec = torch.cat([wt_embed, mt_embed, diff, product], dim=1)

        # ── Handcrafted graph features ─────────────────────────────────────────
        feat_embed = self.feat_proj(data.graph_features.view(-1, 14))

        return self.classifier(torch.cat([gnn_vec, feat_embed], dim=1))
