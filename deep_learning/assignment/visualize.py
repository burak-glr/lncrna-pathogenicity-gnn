import sys
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from torch_geometric.data import Batch

from build_gnn_dataset import LncRNASiameseDataset
from GAT_model import PerturbationGAT
from train import gene_level_split

ROOT_DIR   = sys.argv[1] if len(sys.argv) > 1 else "."
WEIGHTS    = "perturbation_gat_hpc2.pth"
SAMPLE_IDX = int(sys.argv[2]) if len(sys.argv) > 2 else 0

NODE_FEAT_NAMES = [
    'WT_A', 'WT_C', 'WT_G', 'WT_U',
    'MT_A', 'MT_C', 'MT_G', 'MT_U',
    'mut_flag', 'changed', 'dist_decay',
    'δ_sum', 'δ_max',
]
GRAPH_FEAT_NAMES = [
    'Global L1 diff', 'Global Δedges',
    'Global WT edges', 'Global MT edges', 'Global edge diff',
    'Local L1 diff', 'Local Δedges',
    'Local WT edges', 'Local MT edges',
    'Max |δ|', 'Mean |δ|', 'Std δ',
    'Edges strengthened', 'Edges weakened',
]


# ── Setup ─────────────────────────────────────────────────────────────────────

def load_everything():
    device = torch.device('cpu')
    print("Loading dataset...")
    dataset = LncRNASiameseDataset(root_dir=ROOT_DIR)
    _, _, test_idx = gene_level_split(dataset)

    sample = dataset[test_idx[SAMPLE_IDX]]
    batch  = Batch.from_data_list([sample])
    label  = int(sample.y.item())

    model = PerturbationGAT(node_in_dim=13, edge_dim=3, graph_feat_dim=14, hidden_dim=128)
    model.load_state_dict(torch.load(WEIGHTS, map_location=device))
    model.eval()

    with torch.no_grad():
        prob = torch.sigmoid(model(batch)).item()

    print(f"Sample {SAMPLE_IDX} | Label: {'Pathogenic' if label else 'Benign'} | "
          f"Model probability: {prob:.3f} | Nodes: {sample.x.shape[0]}")

    return model, batch, sample, label, prob


# ── Method 1: GAT Attention Weights ───────────────────────────────────────────

def method1_attention(model, batch, sample, ax_layers, ax_avg):
    print("\n[Method 1] Extracting GAT attention weights...")

    n_nodes  = sample.x.shape[0]
    mut_node = int(sample.x[:, 8].argmax().item())
    ei       = batch.edge_index.numpy()

    with torch.no_grad():
        _, attn_dict = model(batch, return_attn=True)

    layer_colors = ['#4C72B0', '#DD8452', '#55A868']
    cumulative   = np.zeros(n_nodes)

    for (name, alpha), color in zip(attn_dict.items(), layer_colors):
        # alpha: [num_edges, num_heads] — average over heads
        attn_mean = alpha.detach().numpy().mean(axis=1)

        node_recv = np.zeros(n_nodes)
        for e, dst in enumerate(ei[1]):
            if dst < n_nodes:
                node_recv[dst] += attn_mean[e]
        if node_recv.max() > 0:
            node_recv /= node_recv.max()

        cumulative += node_recv
        ax_layers.plot(range(n_nodes), node_recv, label=name, color=color, alpha=0.75)

    ax_layers.axvline(mut_node, color='red', linestyle='--', linewidth=1.5, label='SNP site')
    ax_layers.set_xlabel('RNA position (local window)')
    ax_layers.set_ylabel('Normalised attention received')
    ax_layers.set_title('Method 1 — GAT Attention per Layer')
    ax_layers.legend(fontsize=8)

    cumulative /= 3
    bar_colors = ['red' if i == mut_node else '#4C72B0' for i in range(n_nodes)]
    ax_avg.bar(range(n_nodes), cumulative, color=bar_colors, width=1.0)
    ax_avg.axvline(mut_node, color='red', linestyle='--', linewidth=1.5)
    ax_avg.set_xlabel('RNA position')
    ax_avg.set_ylabel('Avg attention')
    ax_avg.set_title('Method 1 — Average Attention Across Layers  (red = SNP)')

    print(f"  Top-5 attended nodes: {np.argsort(cumulative)[::-1][:5].tolist()}")
    print(f"  SNP node rank by attention: "
          f"{int(np.where(np.argsort(cumulative)[::-1] == mut_node)[0][0]) + 1} / {n_nodes}")


# ── Method 2: GNNExplainer ────────────────────────────────────────────────────

def method2_gnnexplainer(model, batch, sample, ax_nodes, ax_edges):
    print("\n[Method 2] Running GNNExplainer...")

    try:
        from torch_geometric.explain import Explainer, GNNExplainer
    except ImportError:
        for ax in (ax_nodes, ax_edges):
            ax.text(0.5, 0.5, 'torch_geometric.explain not available\n'
                    '(requires torch_geometric >= 2.3)',
                    ha='center', va='center', transform=ax.transAxes, fontsize=9)
        print("  Skipped — torch_geometric.explain not available.")
        return

    n_nodes  = sample.x.shape[0]
    mut_node = int(sample.x[:, 8].argmax().item())

    # Wrapper so Explainer can call model(x, edge_index, ...)
    gf = batch.graph_features.clone()
    bv = batch.batch.clone()

    class _Wrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x, edge_index, edge_attr=None, batch=None):
            from torch_geometric.data import Data, Batch as B
            d = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
            d.graph_features = gf
            b = B.from_data_list([d])
            b.graph_features = gf
            b.batch = bv if batch is None else batch
            return self.inner(b)

    wrapper = _Wrapper(model)
    wrapper.eval()

    explainer = Explainer(
        model=wrapper,
        algorithm=GNNExplainer(epochs=150),
        explanation_type='model',
        node_mask_type='attributes',
        edge_mask_type='object',
        model_config=dict(mode='binary_classification',
                          task_level='graph',
                          return_type='raw'),
    )

    explanation = explainer(
        x=batch.x,
        edge_index=batch.edge_index,
        edge_attr=batch.edge_attr,
        batch=batch.batch,
    )

    if explanation.node_mask is not None:
        node_imp = explanation.node_mask.detach().numpy().sum(axis=1)
        bar_colors = ['red' if i == mut_node else '#4C72B0' for i in range(n_nodes)]
        ax_nodes.bar(range(n_nodes), node_imp, color=bar_colors, width=1.0)
        ax_nodes.axvline(mut_node, color='red', linestyle='--', linewidth=1.5)
        ax_nodes.set_xlabel('RNA position')
        ax_nodes.set_ylabel('Node importance')
        ax_nodes.set_title('Method 2 — GNNExplainer Node Importance  (red = SNP)')
        print(f"  Top-5 important nodes: {np.argsort(node_imp)[::-1][:5].tolist()}")
    else:
        ax_nodes.text(0.5, 0.5, 'node_mask is None', ha='center', va='center',
                      transform=ax_nodes.transAxes)

    if explanation.edge_mask is not None:
        edge_imp = explanation.edge_mask.detach().numpy()
        ax_edges.hist(edge_imp, bins=60, color='#4C72B0', edgecolor='white', linewidth=0.3)
        ax_edges.set_xlabel('Edge importance score')
        ax_edges.set_ylabel('Count')
        ax_edges.set_title('Method 2 — GNNExplainer Edge Importance Distribution')
        print(f"  Edge importance: mean={edge_imp.mean():.4f}, max={edge_imp.max():.4f}")
    else:
        ax_edges.text(0.5, 0.5, 'edge_mask is None', ha='center', va='center',
                      transform=ax_edges.transAxes)


# ── Method 3: Captum Integrated Gradients ─────────────────────────────────────

def method3_captum(model, batch, sample, ax_heatmap, ax_graph):
    print("\n[Method 3] Running Captum Integrated Gradients...")

    try:
        from captum.attr import IntegratedGradients
    except ImportError:
        for ax in (ax_heatmap, ax_graph):
            ax.text(0.5, 0.5, 'captum not installed\nRun: pip install captum',
                    ha='center', va='center', transform=ax.transAxes, fontsize=9)
        print("  Skipped — captum not installed.")
        return

    n_nodes  = sample.x.shape[0]
    mut_node = int(sample.x[:, 8].argmax().item())

    ei  = batch.edge_index
    ea  = batch.edge_attr
    bv  = batch.batch
    gf  = batch.graph_features.float()
    if gf.dim() == 1:
        gf = gf.unsqueeze(0)

    def forward_fn(x_in, gf_in):
        from torch_geometric.data import Data, Batch as B
        d = Data(x=x_in, edge_index=ei, edge_attr=ea)
        d.graph_features = gf_in
        b = B.from_data_list([d])
        b.graph_features = gf_in.unsqueeze(0)
        b.batch = bv
        return model(b)

    x_in  = batch.x.float().requires_grad_(True)           # [n_nodes, 13]
    gf_in = gf.squeeze(0).clone().requires_grad_(True)     # [14]

    ig = IntegratedGradients(forward_fn)
    node_attr, gf_attr = ig.attribute(
        inputs=(x_in, gf_in),
        baselines=(torch.zeros_like(x_in), torch.zeros_like(gf_in)),
        n_steps=50,
        internal_batch_size=1,
    )

    node_attr_np = node_attr.detach().numpy()   # [n_nodes, 13]
    gf_attr_np   = gf_attr.detach().numpy()     # [14]

    # Node feature heatmap: window of ±40 nodes around SNP
    half  = 40
    start = max(0, mut_node - half)
    end   = min(n_nodes, mut_node + half)
    win   = node_attr_np[start:end]   # [window, 13]
    snp_x = mut_node - start

    im = ax_heatmap.imshow(win.T, aspect='auto', cmap='RdBu_r', interpolation='nearest')
    ax_heatmap.axvline(snp_x, color='red', linewidth=2, label='SNP')
    ax_heatmap.set_yticks(range(13))
    ax_heatmap.set_yticklabels(NODE_FEAT_NAMES, fontsize=7)
    ax_heatmap.set_xlabel(f'RNA position (window ±{half} nt around SNP)')
    ax_heatmap.set_title('Method 3 — IG Node Feature Attribution Heatmap')
    plt.colorbar(im, ax=ax_heatmap, shrink=0.8, label='Attribution')

    # Graph feature bar chart
    colors = ['#DD4444' if v > 0 else '#4466DD' for v in gf_attr_np]
    ax_graph.barh(range(14), gf_attr_np, color=colors)
    ax_graph.set_yticks(range(14))
    ax_graph.set_yticklabels(GRAPH_FEAT_NAMES, fontsize=7)
    ax_graph.axvline(0, color='black', linewidth=0.8)
    ax_graph.set_xlabel('Attribution score')
    ax_graph.set_title('Method 3 — IG Graph Feature Attribution')

    top_gf  = int(np.argmax(np.abs(gf_attr_np)))
    top_nf  = int(np.abs(node_attr_np).sum(axis=1).argmax())
    print(f"  Most influential graph feature: {GRAPH_FEAT_NAMES[top_gf]} ({gf_attr_np[top_gf]:+.4f})")
    print(f"  Most influential node by IG sum: node {top_nf} (SNP at {mut_node})")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    model, batch, sample, label, prob = load_everything()

    fig = plt.figure(figsize=(20, 20))
    title = (f"Interpretability — Sample {SAMPLE_IDX} | "
             f"Label: {'Pathogenic' if label else 'Benign'} | "
             f"Model prob: {prob:.3f}")
    fig.suptitle(title, fontsize=13, fontweight='bold', y=0.98)

    gs = fig.add_gridspec(4, 2, hspace=0.5, wspace=0.35)
    ax_lay  = fig.add_subplot(gs[0, :])   # Method 1: per-layer attention (full width)
    ax_avg  = fig.add_subplot(gs[1, 0])   # Method 1: average attention
    ax_gnn  = fig.add_subplot(gs[1, 1])   # Method 2: node importance
    ax_ged  = fig.add_subplot(gs[2, 0])   # Method 2: edge distribution
    ax_grf  = fig.add_subplot(gs[2, 1])   # Method 3: graph features
    ax_heat = fig.add_subplot(gs[3, :])   # Method 3: node heatmap (full width)

    method1_attention(model, batch, sample, ax_lay, ax_avg)
    method2_gnnexplainer(model, batch, sample, ax_gnn, ax_ged)
    method3_captum(model, batch, sample, ax_heat, ax_grf)

    out = f"interpretability_sample{SAMPLE_IDX}.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
