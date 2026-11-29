"""
fed_classifier.py — Federated Classifier Head for Alert Triage

Triage pipeline for anomalous windows flagged by the autoencoder:
1. Feature extraction: Unlike the autoencoder (which maps attack templates to UNK=0),
   the classifier hashes ALL templates (normal and attack) into K=2048 feature buckets
   and computes a normalized frequency histogram over each 20-row window.
2. Classes mapped to MITRE ATT&CK tactics:
   - 0: Benign False Alarm (normal windows flagged by anomaly detector)
   - 1: Reconnaissance (nikto, nmap, smtp-user-enum)
   - 2: Credential Attack (hydra)
   - 3: Exploit / Webshell (upload, mail-curl)
3. Confidence-based Abstention:
   If max(softmax(logits)) < confidence_threshold (default 0.70), the window is
   classified as "Unknown" and routed to the Small Language Model (SLM) for explanation.
4. Evaluation:
   Leave-One-Testbed-Out Cross-Validation across the 4 organisations (cup, insect, onion, spiral).
"""
import argparse
import copy
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from fed_common import ARTIFACTS, normalize_template

# MITRE ATT&CK class mapping
CLASS_MAP = {
    "benign": 0,
    "recon": 1,
    "credential": 2,
    "exploit": 3,
}
CLASS_NAMES = ["Benign (False Alarm)", "Reconnaissance", "Credential Attack", "Exploit / Webshell"]
UNKNOWN_CLASS = -1


def map_attack_type_to_class(attack_types: List[str]) -> int:
    """Map raw dataset label strings to MITRE ATT&CK classes."""
    types_set = set(attack_types)
    if "hydra" in types_set:
        return CLASS_MAP["credential"]
    if any(t in types_set for t in ("nikto", "nmap", "smtp-user-enum")):
        return CLASS_MAP["recon"]
    if any(t in types_set for t in ("upload", "mail-curl")):
        return CLASS_MAP["exploit"]
    return CLASS_MAP["recon"]  # fallback for scanner variants


def hash_feature_bucket(template: str, K: int) -> int:
    """Hash all templates (normal + attack) consistently across sites."""
    digest = hashlib.md5(normalize_template(template).encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % K


class ClassifierHead(nn.Module):
    def __init__(self, in_features: int = 2048, hidden_dim: int = 64, num_classes: int = 4, dropout: float = 0.2):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(x))
        h = self.dropout(h)
        return self.fc2(h)

    def predict(self, x: torch.Tensor, confidence_threshold: float = 0.70) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            predicted_classes: Tensor of predicted class indices (-1 indicates 'Unknown' / abstained)
            confidences: Maximum softmax probability
            probs: Full softmax distribution
        """
        logits = self.forward(x)
        probs = F.softmax(logits, dim=-1)
        confs, preds = probs.max(dim=-1)
        abstained_preds = preds.clone()
        abstained_preds[confs < confidence_threshold] = UNKNOWN_CLASS
        return abstained_preds, confs, probs


def extract_window_features(windows: List[dict], templates: Dict[str, str], K: int) -> Tuple[torch.Tensor, torch.Tensor, List[dict]]:
    """Convert windows to normalized bag-of-templates feature vectors."""
    features = []
    labels = []
    kept_windows = []

    for w in windows:
        if w["is_pure_normal"]:
            label = CLASS_MAP["benign"]
        elif w["confirmed_types"]:
            label = map_attack_type_to_class(w["confirmed_types"])
        else:
            continue  # skip ambiguous windows

        counts = torch.zeros(K, dtype=torch.float32)
        for tid in w["template_ids"]:
            tmpl_str = templates.get(str(tid), "")
            if tmpl_str:
                b = hash_feature_bucket(tmpl_str, K)
                counts[b] += 1.0
        # Normalize by window length
        if counts.sum() > 0:
            counts /= counts.sum()

        features.append(counts)
        labels.append(label)
        kept_windows.append(w)

    if not features:
        return torch.zeros((0, K)), torch.zeros(0, dtype=torch.long), []
    return torch.stack(features), torch.tensor(labels, dtype=torch.long), kept_windows


def load_classifier_data(site: str, source: str, K: int, max_benign: int = 500) -> Tuple[torch.Tensor, torch.Tensor, List[dict]]:
    """Load flagged/relevant windows for a site. Subsamples benign to maintain balanced triage."""
    prefix = f"{ARTIFACTS}/{site}_{source}"
    windows = json.load(open(f"{prefix}_windows.json"))
    templates = json.load(open(f"{prefix}_templates.json"))

    attack_windows = [w for w in windows if w["confirmed_types"]]
    normal_windows = [w for w in windows if w["is_pure_normal"]]
    
    # Randomly subsample normal windows so benign false alarms do not completely dwarf attack classes
    rng = random.Random(42)
    rng.shuffle(normal_windows)
    selected_normal = normal_windows[:max_benign]

    combined = attack_windows + selected_normal
    rng.shuffle(combined)
    return extract_window_features(combined, templates, K)


def train_classifier(model: nn.Module, x: torch.Tensor, y: torch.Tensor, epochs: int = 20, lr: float = 2e-3, bs: int = 32):
    if len(x) == 0:
        return
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(x)

    # Balanced class weights to handle severe class imbalance (500 benign vs 15 hydra)
    counts = torch.bincount(y, minlength=4).float()
    weights = (1.0 / (counts + 1.0))
    weights = (weights / weights.sum() * 4.0).to(x.device)

    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            logits = model(x[idx])
            loss = F.cross_entropy(logits, y[idx], weight=weights)
            loss.backward()
            opt.step()


def fedavg_classifier(states: List[dict], weights: List[float]) -> dict:
    total = float(sum(weights))
    avg = {}
    for k in states[0]:
        if states[0][k].is_floating_point():
            avg[k] = sum(s[k] * (w / total) for s, w in zip(states, weights))
        else:
            avg[k] = states[0][k].clone()
    return avg


def evaluate_classifier(model: nn.Module, x: torch.Tensor, y: torch.Tensor, conf_thr: float = 0.70) -> dict:
    model.eval()
    with torch.no_grad():
        preds, confs, _ = model.predict(x, confidence_threshold=conf_thr)
        
        total = len(y)
        if total == 0:
            return {"accuracy": float("nan"), "coverage": 0.0, "unknown_count": 0}

        unknown_mask = (preds == UNKNOWN_CLASS)
        unknown_count = int(unknown_mask.sum().item())
        coverage = (total - unknown_count) / total

        # Accuracy on confident predictions
        confident_mask = ~unknown_mask
        if confident_mask.sum() > 0:
            correct = (preds[confident_mask] == y[confident_mask]).sum().item()
            confident_acc = correct / confident_mask.sum().item()
        else:
            confident_acc = float("nan")

        # Overall accuracy (unknown treated as incorrect)
        overall_acc = (preds == y).sum().item() / total

        # Per-class breakdown
        class_stats = {}
        for c_idx, c_name in enumerate(CLASS_NAMES):
            c_mask = (y == c_idx)
            n_c = int(c_mask.sum().item())
            if n_c > 0:
                c_preds = preds[c_mask]
                c_correct = int((c_preds == c_idx).sum().item())
                c_unknown = int((c_preds == UNKNOWN_CLASS).sum().item())
                class_stats[c_name] = {
                    "total": n_c,
                    "correct": c_correct,
                    "accuracy": c_correct / n_c,
                    "routed_to_slm": c_unknown,
                }

        return {
            "total_windows": total,
            "overall_accuracy": overall_acc,
            "confident_accuracy": confident_acc,
            "coverage": coverage,
            "routed_to_slm": unknown_count,
            "class_stats": class_stats,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="access", choices=["access", "auth", "syslog"])
    ap.add_argument("--sites", nargs="+", default=["cup", "insect", "onion", "spiral"])
    ap.add_argument("--K", type=int, default=2048)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--local_epochs", type=int, default=2)
    ap.add_argument("--conf_threshold", type=float, default=0.70)
    ap.add_argument("--save_global", action="store_true", help="train a global model on all sites and save to models/classifier_{source}_global.pt")
    args = ap.parse_args()

    print(f"=== Federated Classifier Head: Leave-One-Testbed-Out CV ({args.source}) ===")
    print(f"Feature buckets: K={args.K} | Confidence threshold: {args.conf_threshold*100:.0f}%\n")

    # Load data for all sites
    site_data = {}
    for s in args.sites:
        x, y, w = load_classifier_data(s, args.source, args.K)
        site_data[s] = (x, y, w)
        class_counts = Counter(y.tolist())
        print(f"[{s:<7s}] Windows: {len(y):4d} | Benign: {class_counts.get(0, 0):3d} | "
              f"Recon: {class_counts.get(1, 0):3d} | Credential: {class_counts.get(2, 0):2d} | "
              f"Exploit: {class_counts.get(3, 0):2d}")

    # Leave-One-Testbed-Out Cross-Validation
    cv_results = {}
    for test_site in args.sites:
        train_sites = [s for s in args.sites if s != test_site]
        print(f"\n--- Fold: Test on [{test_site}] | Federated Training on {train_sites} ---")

        # Init model
        global_model = ClassifierHead(in_features=args.K, hidden_dim=64, num_classes=4)
        
        # Federated training rounds
        for r in range(1, args.rounds + 1):
            states, weights = [], []
            for s in train_sites:
                x_s, y_s, _ = site_data[s]
                local_m = copy.deepcopy(global_model)
                train_classifier(local_m, x_s, y_s, epochs=args.local_epochs)
                states.append(local_m.state_dict())
                weights.append(len(x_s))
            global_model.load_state_dict(fedavg_classifier(states, weights))

        # Evaluate on held-out testbed
        test_x, test_y, _ = site_data[test_site]
        eval_metrics = evaluate_classifier(global_model, test_x, test_y, conf_thr=args.conf_threshold)
        cv_results[test_site] = eval_metrics

        print(f"  Overall Accuracy:    {eval_metrics['overall_accuracy']*100:5.1f}%")
        print(f"  Confident Accuracy:  {eval_metrics['confident_accuracy']*100:5.1f}%")
        print(f"  Coverage:            {eval_metrics['coverage']*100:5.1f}% (answered without SLM)")
        print(f"  Routed to SLM:       {eval_metrics['routed_to_slm']} / {eval_metrics['total_windows']} windows")
        for c_name, stats in eval_metrics["class_stats"].items():
            print(f"    {c_name:<24s}: {stats['correct']:3d}/{stats['total']:3d} ({stats['accuracy']*100:5.1f}%) "
                  f"[routed to SLM: {stats['routed_to_slm']}]")

        # Save model for the fold
        os.makedirs("models", exist_ok=True)
        torch.save(global_model.state_dict(), f"models/classifier_{args.source}_heldout_{test_site}.pt")

    # Aggregate cross-validation summary
    print("\n" + "=" * 60)
    print("=== SUMMARY: Leave-One-Testbed-Out Cross-Validation ===")
    print("=" * 60)
    avg_cov = sum(r["coverage"] for r in cv_results.values()) / len(cv_results)
    avg_acc = sum(r["overall_accuracy"] for r in cv_results.values()) / len(cv_results)
    avg_conf_acc = sum(r["confident_accuracy"] for r in cv_results.values()) / len(cv_results)
    print(f"Mean Coverage (Decided by Classifier): {avg_cov*100:.1f}%")
    print(f"Mean Confident Accuracy:             {avg_conf_acc*100:.1f}%")
    print(f"Mean Overall Accuracy:               {avg_acc*100:.1f}%\n")

    out_file = f"results/classifier_{args.source}_loto.json"
    os.makedirs("results", exist_ok=True)
    json.dump({"config": vars(args), "results": cv_results, "summary": {"avg_coverage": avg_cov, "avg_confident_acc": avg_conf_acc, "avg_overall_acc": avg_acc}},
              open(out_file, "w"), indent=2)
    print(f"Saved classifier benchmark -> {out_file}")

    if args.save_global:
        print("\n--- Training Global Federated Classifier on ALL sites ---")
        full_model = ClassifierHead(in_features=args.K, hidden_dim=64, num_classes=4)
        for r in range(1, args.rounds + 1):
            states, weights = [], []
            for s in args.sites:
                x_s, y_s, _ = site_data[s]
                local_m = copy.deepcopy(full_model)
                train_classifier(local_m, x_s, y_s, epochs=args.local_epochs)
                states.append(local_m.state_dict())
                weights.append(len(x_s))
            full_model.load_state_dict(fedavg_classifier(states, weights))
        os.makedirs("models", exist_ok=True)
        gpath = f"models/classifier_{args.source}_global.pt"
        torch.save(full_model.state_dict(), gpath)
        print(f"Saved full global classifier -> {gpath}")


if __name__ == "__main__":
    main()
