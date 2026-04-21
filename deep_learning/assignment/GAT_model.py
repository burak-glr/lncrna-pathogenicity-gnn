import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, GlobalAttention, global_max_pool


class GATBlock(nn.Module):
    """Single GAT layer with residual connection and layer norm."""
    def __init__(self, in_dim, out_dim, heads, edge_dim, dropout):
        super().__init__()
        self.conv = GATv2Conv(in_dim, out_dim, heads=heads, concat=True, edge_dim=edge_dim, dropout=dropout)
        self.norm = nn.LayerNorm(out_dim * heads)
        self.residual = nn.Linear(in_dim, out_dim * heads) if in_dim != out_dim * heads else nn.Identity()
        
    def forward(self, x, edge_index, edge_attr, return_attn=False):
        identity = self.residual(x)
        if return_attn:
            out, (_, alpha) = self.conv(x, edge_index, edge_attr, return_attention_weights=True)
        else:
            out = self.conv(x, edge_index, edge_attr)
        out = self.norm(out + identity)
        out = F.leaky_relu(out)
        if return_attn:
            return out, alpha
        return out


class PerturbationGAT(nn.Module):
    """
    Hybrid Perturbation GAT: combines learned GNN embeddings with 
    handcrafted graph-level features proven effective by the RF baseline.
    
    The GNN learns spatial structural patterns, while the handcrafted features
    provide the classifier with direct access to aggregate perturbation statistics
    (total L1 delta, edge counts, etc.) that the GNN's message-passing struggles
    to extract on its own.
    """
    def __init__(self, node_in_dim=13, edge_dim=3, graph_feat_dim=14, 
                 hidden_dim=128, heads=4, dropout=0.2):
        super(PerturbationGAT, self).__init__()
        
        # Edge feature projection
        self.edge_proj = nn.Sequential(
            nn.Linear(edge_dim, 16),
            nn.Tanh(),
            nn.Linear(16, 16)
        )
        proj_edge_dim = 16
        
        # Input projection
        self.input_proj = nn.Linear(node_in_dim, hidden_dim * heads)
        
        # GAT blocks with residual connections
        self.block1 = GATBlock(hidden_dim * heads, hidden_dim, heads, proj_edge_dim, dropout)
        self.block2 = GATBlock(hidden_dim * heads, hidden_dim, heads, proj_edge_dim, dropout)
        
        # Final conv
        self.conv_final = GATv2Conv(hidden_dim * heads, hidden_dim, heads=1, concat=False, 
                                     edge_dim=proj_edge_dim, dropout=dropout)
        self.norm_final = nn.LayerNorm(hidden_dim)
        
        # JK projection
        jk_dim = (hidden_dim * heads) * 2 + hidden_dim
        self.jk_proj = nn.Linear(jk_dim, hidden_dim)
        
        # Pooling
        self.pool_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        self.pool = GlobalAttention(gate_nn=self.pool_gate)
        
        # GNN output: attention_pool + max_pool = hidden_dim * 2
        self.gnn_out_dim = hidden_dim * 2
        gnn_out_dim = self.gnn_out_dim
        
        # Handcrafted feature processing
        self.feat_proj = nn.Sequential(
            nn.Linear(graph_feat_dim, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(),
            nn.Linear(32, 32),
            nn.LeakyReLU(),
        )
        
        # Classifier: GNN embedding + processed handcrafted features
        combined_dim = gnn_out_dim + 32
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, data, use_gnn=True, return_attn=False):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        graph_features = data.graph_features.view(-1, 14)

        if use_gnn:
            if edge_attr is not None:
                if edge_attr.dim() == 1:
                    edge_attr = edge_attr.view(-1, 1)
                edge_attr = self.edge_proj(edge_attr)

            x = F.leaky_relu(self.input_proj(x))

            if return_attn:
                x1, attn1 = self.block1(x, edge_index, edge_attr, return_attn=True)
                x2, attn2 = self.block2(x1, edge_index, edge_attr, return_attn=True)
                x3, (_, attn3) = self.conv_final(x2, edge_index, edge_attr, return_attention_weights=True)
                x3 = F.leaky_relu(self.norm_final(x3))
            else:
                x1 = self.block1(x, edge_index, edge_attr)
                x2 = self.block2(x1, edge_index, edge_attr)
                x3 = F.leaky_relu(self.norm_final(self.conv_final(x2, edge_index, edge_attr)))

            x_jk = torch.cat([x1, x2, x3], dim=1)
            x_jk = self.jk_proj(x_jk)

            x_attn = self.pool(x_jk, batch)
            x_max = global_max_pool(x_jk, batch)
            gnn_embed = torch.cat([x_attn, x_max], dim=1)
        else:
            gnn_embed = torch.zeros(graph_features.size(0), self.gnn_out_dim,
                                    device=graph_features.device)

        feat_embed = self.feat_proj(graph_features)
        combined = torch.cat([gnn_embed, feat_embed], dim=1)
        logits = self.classifier(combined)

        if return_attn:
            return logits, {'layer1': attn1, 'layer2': attn2, 'layer3': attn3}
        return logits
