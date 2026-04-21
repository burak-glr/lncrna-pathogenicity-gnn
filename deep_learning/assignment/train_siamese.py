import torch
import torch.nn as nn
import sys
import numpy as np
from torch_geometric.loader import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score

from collections import defaultdict
from build_gnn_dataset import LncRNASiameseDataset
from siamese_gat import SiameseGAT
from train import FocalLoss


def balanced_gene_split(dataset, train_ratio=0.8, val_ratio=0.1, seed=42):
    """
    Gene-level split done separately per class, then undersampled to equal counts.
    This prevents both data leakage (gene-level) and class imbalance.
    """
    rng = np.random.RandomState(seed)

    # Separate indices by class
    path_idx   = [i for i, p in enumerate(dataset.pairs) if p['label'] == 1.0]
    benign_idx = [i for i, p in enumerate(dataset.pairs) if p['label'] == 0.0]

    def gene_split(indices):
        gene_to_idx = defaultdict(list)
        for i in indices:
            gene_to_idx[dataset.pairs[i]['gene']].append(i)

        genes = list(gene_to_idx.keys())
        rng.shuffle(genes)

        n_train = int(len(genes) * train_ratio)
        n_val   = int(len(genes) * val_ratio)

        train = [i for g in genes[:n_train]                for i in gene_to_idx[g]]
        val   = [i for g in genes[n_train:n_train + n_val] for i in gene_to_idx[g]]
        test  = [i for g in genes[n_train + n_val:]        for i in gene_to_idx[g]]
        return train, val, test

    p_train, p_val, p_test     = gene_split(path_idx)
    b_train, b_val, b_test     = gene_split(benign_idx)

    def balance(pos, neg):
        n = min(len(pos), len(neg))
        pos_bal = rng.choice(pos, n, replace=False).tolist()
        neg_bal = rng.choice(neg, n, replace=False).tolist()
        combined = pos_bal + neg_bal
        rng.shuffle(combined)
        return combined

    train_idx = balance(p_train, b_train)
    val_idx   = balance(p_val,   b_val)
    test_idx  = balance(p_test,  b_test)

    n_tr = len(train_idx) // 2
    n_va = len(val_idx)   // 2
    n_te = len(test_idx)  // 2
    print(f"Balanced gene-level split:")
    print(f"  Train: {n_tr} pathogenic + {n_tr} benign = {len(train_idx)} total")
    print(f"  Val:   {n_va} pathogenic + {n_va} benign = {len(val_idx)} total")
    print(f"  Test:  {n_te} pathogenic + {n_te} benign = {len(test_idx)} total")

    return train_idx, val_idx, test_idx


def run_training():
    BS       = 64
    EPOCHS   = 40
    ROOT_DIR = sys.argv[1] if len(sys.argv) > 1 else "."

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on: {device}")

    # ── Dataset ───────────────────────────────────────────────────────────────
    dataset = LncRNASiameseDataset(root_dir=ROOT_DIR)
    train_idx, val_idx, test_idx = balanced_gene_split(dataset)

    train_dataset = torch.utils.data.Subset(dataset, train_idx)
    val_dataset   = torch.utils.data.Subset(dataset, val_idx)

    train_loader = DataLoader(train_dataset, batch_size=BS, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_dataset,   batch_size=BS, shuffle=False, num_workers=0)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = SiameseGAT(node_in_dim=8, edge_dim=1, hidden_dim=128,
                       graph_feat_dim=14).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Siamese GAT parameters: {total_params:,}")

    criterion = FocalLoss(gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=1e-6)

    best_val_auroc = 0.0

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for batch_idx, batch_data in enumerate(train_loader):
            batch_data = batch_data.to(device)
            optimizer.zero_grad()

            logits = model(batch_data)
            loss   = criterion(logits, batch_data.y.view(-1, 1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

            if batch_idx % 50 == 0:
                preds = (torch.sigmoid(logits) >= 0.5).float()
                acc   = (preds.view(-1) == batch_data.y).float().mean().item()
                print(f"  Epoch {epoch} | Batch {batch_idx}/{len(train_loader)} "
                      f"| Loss: {loss.item():.4f} | Acc: {acc:.4f}")

        scheduler.step()

        # ── Validation ────────────────────────────────────────────────────────
        model.eval()
        val_loss = 0.0
        all_preds, all_targets = [], []

        with torch.no_grad():
            for batch_data in val_loader:
                batch_data = batch_data.to(device)
                logits = model(batch_data)
                val_loss += criterion(logits, batch_data.y.view(-1, 1)).item()
                all_preds.extend(torch.sigmoid(logits).cpu().numpy())
                all_targets.extend(batch_data.y.cpu().numpy())

        binary_preds = (np.array(all_preds) >= 0.5).astype(int)
        accuracy = (binary_preds.flatten() == np.array(all_targets)).mean()

        try:
            auroc = roc_auc_score(all_targets, all_preds)
            auprc = average_precision_score(all_targets, all_preds)
        except ValueError:
            auroc, auprc = 0.0, 0.0

        avg_train_loss = total_loss  / len(train_loader)
        avg_val_loss   = val_loss    / len(val_loader)
        current_lr     = optimizer.param_groups[0]['lr']

        print(f"── Epoch {epoch:03d} ──  Train Loss: {avg_train_loss:.4f}  |  "
              f"Val Loss: {avg_val_loss:.4f}  |  Acc: {accuracy:.4f}  |  "
              f"AUROC: {auroc:.4f}  |  AUPRC: {auprc:.4f}  |  LR: {current_lr:.2e}")

        if auroc > best_val_auroc:
            best_val_auroc = auroc
            torch.save(model.state_dict(), 'siamese_gat_best.pth')
            print(f"  >> New best model saved (AUROC: {auroc:.4f})")

        print()


if __name__ == "__main__":
    run_training()
