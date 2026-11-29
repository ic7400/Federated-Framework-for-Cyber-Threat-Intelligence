"""
dp_fed_experiment.py — Differential Privacy (DP-FedAvg) Noise Sensitivity Sweep

Measures the privacy-utility trade-off for the federated autoencoder:
1. Client-level L2 update clipping: ||W_k - W_global||_2 <= C
2. Calibrated Gaussian noise addition: N(0, (sigma * C / K)^2 * I)
3. Noise multiplier sweep: sigma in [0.0, 0.005, 0.01, 0.02, 0.05, 0.10]
4. Evaluates AUROC, FPR, and Attack Recall across all 4 enterprise testbeds.
"""
import argparse
import copy
import json
import math
import os
import sys
from typing import Dict, List, Tuple

import torch

sys.path.insert(0, "src/ingestion")
sys.path.insert(0, "src/models")
from autoencoder import LogAutoencoder
from fed_common import (
    WINDOW_SIZE,
    count_collisions,
    evaluate,
    load_site,
    mean_val_loss,
    train_epochs,
)


def compute_update_norm(update: Dict[str, torch.Tensor]) -> float:
    """Calculate total L2 norm of update across all floating point parameters."""
    total_sq = 0.0
    for p in update.values():
        if p.is_floating_point():
            total_sq += p.norm(2).item() ** 2
    return math.sqrt(total_sq)


def clip_update(update: Dict[str, torch.Tensor], C: float) -> Tuple[Dict[str, torch.Tensor], float]:
    """Clip client update to max L2 norm C."""
    norm = compute_update_norm(update)
    scaling = min(1.0, C / (norm + 1e-9))
    clipped = {}
    for k, v in update.items():
        if v.is_floating_point():
            clipped[k] = v * scaling
        else:
            clipped[k] = v.clone()
    return clipped, norm


def dp_fedavg(
    global_state: Dict[str, torch.Tensor],
    client_states: List[Dict[str, torch.Tensor]],
    C: float,
    sigma: float,
    rng: torch.Generator,
) -> Tuple[Dict[str, torch.Tensor], List[float]]:
    """
    DP-FedAvg:
    1. delta_k = W_k - W_global
    2. delta_clipped_k = clip(delta_k, C)
    3. aggregate = (1/K) * sum(delta_clipped_k) + N(0, (sigma*C/K)^2 * I)
    4. W_new = W_global + aggregate
    """
    K = len(client_states)
    client_updates = []
    client_norms = []

    for cs in client_states:
        delta = {}
        for k in global_state:
            if global_state[k].is_floating_point():
                delta[k] = cs[k] - global_state[k]
            else:
                delta[k] = cs[k]
        clipped_delta, norm = clip_update(delta, C)
        client_updates.append(clipped_delta)
        client_norms.append(norm)

    # Average clipped updates
    avg_delta = {}
    noise_std = (sigma * C) / K if K > 0 else 0.0

    for k in global_state:
        if global_state[k].is_floating_point():
            sum_delta = sum(u[k] for u in client_updates)
            mean_d = sum_delta / float(K)
            if noise_std > 0:
                noise = torch.randn(mean_d.size(), generator=rng, dtype=mean_d.dtype, device=mean_d.device) * noise_std
                avg_delta[k] = mean_d + noise
            else:
                avg_delta[k] = mean_d
        else:
            avg_delta[k] = global_state[k]

    # Apply to global model
    new_global = {}
    for k in global_state:
        if global_state[k].is_floating_point():
            new_global[k] = global_state[k] + avg_delta[k]
        else:
            new_global[k] = global_state[k].clone()

    return new_global, client_norms


def run_dp_experiment(
    source: str = "access",
    sites_list: List[str] = None,
    K_buckets: int = 4096,
    rounds: int = 10,
    local_epochs: int = 1,
    C: float = 2.0,
    sigmas: List[float] = None,
    seed: int = 42,
) -> dict:
    if sites_list is None:
        sites_list = ["cup", "spiral", "insect", "onion"]
    if sigmas is None:
        sigmas = [0.0, 0.005, 0.01, 0.02, 0.05, 0.10]

    # Load all sites
    sites = []
    for s in sites_list:
        try:
            sites.append(load_site(s, source, K_buckets, seed, train_frac=1.0, val_frac=0.1))
        except Exception as e:
            print(f"[skip] {s}: {e}")

    print(f"\n{'='*75}")
    print(f" DP-FedAvg Noise Sensitivity Sweep (source: {source}, K={K_buckets}, rounds={rounds})")
    print(f" Clipping Bound C = {C} | Tested Sigmas: {sigmas}")
    print(f"{'='*75}\n")

    torch.manual_seed(seed)
    base_model = LogAutoencoder(vocab_size=K_buckets, window_size=WINDOW_SIZE, d_model=64, bottleneck_dim=32)
    init_state = copy.deepcopy(base_model.state_dict())

    # Pre-estimate update norms on round 1 to verify C
    sample_model = copy.deepcopy(base_model)
    first_round_norms = []
    for s in sites:
        loc = copy.deepcopy(sample_model)
        train_epochs(loc, s.train_x, local_epochs, gen=torch.Generator().manual_seed(seed))
        delta = {k: loc.state_dict()[k] - sample_model.state_dict()[k] for k in sample_model.state_dict() if loc.state_dict()[k].is_floating_point()}
        first_round_norms.append(compute_update_norm(delta))
    
    med_norm = sorted(first_round_norms)[len(first_round_norms) // 2]
    print(f"Sample Round 1 Client Update L2 Norms: {[round(n, 3) for n in first_round_norms]}")
    print(f"Median Client Norm: {med_norm:.3f} | Configured Clipping C: {C:.3f}\n")

    results_by_sigma = {}

    print(f"{'Sigma (Noise)':<15s}{'Mean AUROC':<15s}{'Mean FPR':<15s}{'Mean Recall':<15s}{'Status'}")
    print("-" * 75)

    for sigma in sigmas:
        rng = torch.Generator().manual_seed(seed * 100 + int(sigma * 10000))
        global_model = LogAutoencoder(vocab_size=K_buckets, window_size=WINDOW_SIZE, d_model=64, bottleneck_dim=32)
        global_model.load_state_dict(copy.deepcopy(init_state))

        for r in range(1, rounds + 1):
            client_states = []
            for s in sites:
                local_m = copy.deepcopy(global_model)
                train_epochs(local_m, s.train_x, local_epochs, gen=torch.Generator().manual_seed(seed * 1000 + r))
                client_states.append(local_m.state_dict())

            new_state, _ = dp_fedavg(global_model.state_dict(), client_states, C=C, sigma=sigma, rng=rng)
            global_model.load_state_dict(new_state)

        # Evaluate across all sites
        site_metrics = {s.name: evaluate(global_model, s) for s in sites}
        
        # Summary over sites for mean-pooling mode
        aurocs = [site_metrics[s.name]["mean"]["auroc"] for s in sites if s.attack_x.numel()]
        fprs = [site_metrics[s.name]["mean"]["fpr"] for s in sites]
        recalls = [site_metrics[s.name]["mean"]["recall"] for s in sites if s.attack_x.numel()]

        mean_auc = sum(aurocs) / len(aurocs)
        mean_fpr = sum(fprs) / len(fprs)
        mean_rec = sum(recalls) / len(recalls)

        status = "Robust" if mean_auc >= 0.98 else ("Mild Degradation" if mean_auc >= 0.90 else "Severe Collapse")
        print(f"{sigma:<15.3f}{mean_auc:<15.4f}{mean_fpr*100:<14.2f}%{mean_rec*100:<14.1f}%{status}")

        results_by_sigma[str(sigma)] = {
            "sigma": sigma,
            "C": C,
            "mean_auroc": round(mean_auc, 4),
            "mean_fpr": round(mean_fpr, 4),
            "mean_recall": round(mean_rec, 4),
            "status": status,
            "site_metrics": site_metrics,
        }

    # Save to results
    os.makedirs("results", exist_ok=True)
    out_file = "results/dp_fedavg_noise_sweep.json"
    json.dump({
        "source": source,
        "clipping_bound_C": C,
        "rounds": rounds,
        "tested_sigmas": sigmas,
        "sweep_results": results_by_sigma,
    }, open(out_file, "w"), indent=2)

    print(f"\n[✓] Saved DP-FedAvg noise sensitivity analysis -> {out_file}\n")
    return results_by_sigma


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="access")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--C", type=float, default=2.5, help="L2 clipping norm")
    args = ap.parse_args()

    run_dp_experiment(source=args.source, rounds=args.rounds, C=args.C)
