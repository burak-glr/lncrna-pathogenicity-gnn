import sys
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from torch_geometric.loader import DataLoader

from build_gnn_dataset import LncRNASiameseDataset
from GAT_model import PerturbationGAT
from train import gene_level_split

ROOT_DIR = sys.argv[1] if len(sys.argv) > 1 else "."
WEIGHTS  = "perturbation_gat_hpc2.pth"
BS       = 64


def extract_embeddings(model, loader, device):
    """Extract the combined embedding (just before classifier) using a forward hook."""
    embeddings, labels, probs = [], [], []

    captured = []
    def hook(module, inp, out):
        captured.append(inp[0].detach().cpu())

    handle = model.classifier[0].register_forward_hook(hook)

    model.eval()
    with torch.no_grad():
        for batch in loader:
            captured.clear()
            batch = batch.to(device)
            logit = model(batch)
            prob  = torch.sigmoid(logit).cpu().squeeze().tolist()
            lbl   = batch.y.cpu().squeeze().tolist()

            if isinstance(prob, float):
                prob = [prob]
                lbl  = [lbl]

            embeddings.append(captured[0].numpy())
            probs.extend(prob)
            labels.extend(lbl)

    handle.remove()

    embeddings = np.vstack(embeddings)
    labels     = np.array(labels)
    probs      = np.array(probs)
    return embeddings, labels, probs


def main():
    device = torch.device('cpu')

    print("Loading dataset...")
    dataset = LncRNASiameseDataset(root_dir=ROOT_DIR)
    _, _, test_idx = gene_level_split(dataset)
    test_dataset = torch.utils.data.Subset(dataset, test_idx)
    test_loader  = DataLoader(test_dataset, batch_size=BS, shuffle=False, num_workers=0)

    model = PerturbationGAT(node_in_dim=13, edge_dim=3, graph_feat_dim=14, hidden_dim=128)
    model.load_state_dict(torch.load(WEIGHTS, map_location=device))
    model.eval()

    print(f"Extracting embeddings for {len(test_dataset)} test samples...")
    emb, labels, probs = extract_embeddings(model, test_loader, device)
    print(f"Embedding shape: {emb.shape}")

    # Standardise before t-SNE
    emb_scaled = StandardScaler().fit_transform(emb)

    print("Running t-SNE (this may take a minute)...")
    tsne = TSNE(n_components=2, perplexity=40, max_iter=1000,
                random_state=42, verbose=1)
    coords = tsne.fit_transform(emb_scaled)

    preds   = (probs >= 0.5).astype(int)
    correct = (preds == labels.astype(int))

    path_mask  = labels == 1
    benign_mask = labels == 0

    # ── Figure ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle(f't-SNE of Model Embeddings — {len(labels)} test samples',
                 fontsize=14, fontweight='bold')

    # Panel 1: colour by true label
    ax = axes[0]
    ax.scatter(coords[benign_mask, 0], coords[benign_mask, 1],
               c='#4C72B0', s=8, alpha=0.5, label='Benign', rasterized=True)
    ax.scatter(coords[path_mask, 0], coords[path_mask, 1],
               c='#DD4444', s=8, alpha=0.5, label='Pathogenic', rasterized=True)
    ax.set_title('Coloured by True Label')
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    ax.legend(markerscale=3, fontsize=9)

    # Panel 2: colour by predicted probability
    ax = axes[1]
    sc = ax.scatter(coords[:, 0], coords[:, 1],
                    c=probs, cmap='RdBu_r', vmin=0, vmax=1,
                    s=8, alpha=0.6, rasterized=True)
    plt.colorbar(sc, ax=ax, label='Predicted probability (pathogenic)')
    ax.set_title('Coloured by Model Probability')
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')

    # Panel 3: correct vs wrong predictions
    ax = axes[2]
    ax.scatter(coords[correct, 0], coords[correct, 1],
               c='#2ca02c', s=8, alpha=0.4, label='Correct', rasterized=True)
    ax.scatter(coords[~correct, 0], coords[~correct, 1],
               c='#ff7f0e', s=12, alpha=0.7, label='Wrong', rasterized=True)
    ax.set_title('Coloured by Prediction Correctness')
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    acc = correct.mean() * 100
    ax.legend(markerscale=3, fontsize=9,
              title=f'Test acc: {acc:.1f}%', title_fontsize=9)

    plt.tight_layout()
    out = 'tsne_embeddings.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f"\nSaved → {out}")

    # Summary stats
    print(f"\nTest set: {path_mask.sum()} pathogenic, {benign_mask.sum()} benign")
    print(f"Accuracy: {acc:.1f}%")
    print(f"Prob range: [{probs.min():.3f}, {probs.max():.3f}]  mean={probs.mean():.3f}")


if __name__ == "__main__":
    main()
