"""
fed_efficient_comm.py — Communication-Efficient Federated Learning

Evaluates Bandwidth-Optimized FedAvg via:
1. Weight Tying (Weight Sharing): Ties output projection matrix to token embedding matrix,
   eliminating 262,144 redundant parameters (37.4% model reduction).
2. FP16 Quantized Network Transmission: Casts model updates to 16-bit half precision
   before client-server communication, halving wire payload.

Benchmarks 3 Modes:
- Baseline FedAvg (Full FP32, Untied): 701k parameters, 4 bytes/param (~80.3 MB / client)
- Tied-Weights FedAvg (FP32): 439k unique parameters, 4 bytes/param (~50.3 MB / client)
- Tied-Weights + FP16 FedAvg: 439k unique parameters, 2 bytes/param (~25.1 MB / client)
"""
import argparse
import copy
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import torch

sys.path.insert(0, "src/ingestion")
sys.path.insert(0, "src/models")
from autoencoder import LogAutoencoder
from fed_common import (
    WINDOW_SIZE,
    count_collisions,
    evaluate,
    fedavg,
    load_site,
    mean_val_loss,
    train_epochs,
)


def count_unique_parameters(model: torch.nn.Module) -> int:
    """Count unique parameter elements, avoiding double-counting tied weights."""
    unique_params = set()
    total_elements = 0
    for p in model.parameters():
        if p.data_ptr() not in unique_params:
            unique_params.add(p.data_ptr())
            total_elements += p.numel()
    return total_elements


def quantize_state_fp16(state: Dict[str, torch.Tensor], tied: bool = False) -> Dict[str, torch.Tensor]:
    """Simulate wire transfer in FP16. If tied, omit redundant output_head.weight."""
    q = {}
    for k, v in state.items():
        if tied and k == "output_head.weight":
            continue  # Don't transmit tied matrix across the wire
        if v.is_floating_point():
            q[k] = v.half()
        else:
            q[k] = v.clone()
    return q


def dequantize_state_fp32(q_state: Dict[str, torch.Tensor], tied: bool = False) -> Dict[str, torch.Tensor]:
    """Decompress received FP16 tensors back to FP32. If tied, mirror token_embedding.weight."""
    d = {}
    for k, v in q_state.items():
        if v.is_floating_point():
            d[k] = v.float()
        else:
            d[k] = v.clone()
    if tied and "output_head.weight" not in d:
        d["output_head.weight"] = d["token_embedding.weight"]
    return d


def run_efficient_fedavg(
    source: str = "access",
    sites_list: List[str] = None,
    K: int = 4096,
    rounds: int = 15,
    local_epochs: int = 1,
    tie_weights: bool = False,
    use_fp16: bool = False,
    seed: int = 42,
) -> dict:
    if sites_list is None:
        sites_list = ["cup", "spiral", "insect", "onion"]

    sites = []
    for s in sites_list:
        try:
            sites.append(load_site(s, source, K, seed, train_frac=1.0, val_frac=0.1))
        except Exception as e:
            print(f"[skip] {s}: {e}")

    torch.manual_seed(seed)
    global_model = LogAutoencoder(
        vocab_size=K,
        window_size=WINDOW_SIZE,
        d_model=64,
        bottleneck_dim=32,
        tie_weights=tie_weights,
    )

    unique_params = count_unique_parameters(global_model)
    bytes_per_param = 2 if use_fp16 else 4
    transfer_bytes_per_round = unique_params * bytes_per_param * 2  # Uplink + Downlink
    total_transfer_mb = (transfer_bytes_per_round * rounds) / (1024 * 1024)

    mode_label = f"Tied-Weights + FP16" if (tie_weights and use_fp16) else ("Tied-Weights (FP32)" if tie_weights else "Baseline (Untied, FP32)")
    print(f"\n--- Running: {mode_label} ---")
    print(f"Unique Parameters: {unique_params:,} | Precision: {'FP16 (2 bytes)' if use_fp16 else 'FP32 (4 bytes)'}")
    print(f"Communication per Round: {transfer_bytes_per_round / (1024*1024):.2f} MB | Total {rounds} Rounds: {total_transfer_mb:.2f} MB / client")

    val_curve = []
    for r in range(1, rounds + 1):
        states, weights = [], []
        global_state = global_model.state_dict()

        for s in sites:
            local_model = LogAutoencoder(
                vocab_size=K,
                window_size=WINDOW_SIZE,
                d_model=64,
                bottleneck_dim=32,
                tie_weights=tie_weights,
            )
            local_model.load_state_dict(global_state)

            g = torch.Generator().manual_seed(seed * 1000 + r)
            train_epochs(local_model, s.train_x, local_epochs, gen=g)

            # Simulated Network Wire Transfer: client sends state up
            client_dict = local_model.state_dict()
            if use_fp16:
                wire_dict = quantize_state_fp16(client_dict, tied=tie_weights)
                server_recv_dict = dequantize_state_fp32(wire_dict, tied=tie_weights)
            else:
                server_recv_dict = client_dict

            states.append(server_recv_dict)
            weights.append(len(s.train_x))

        # Server-side FedAvg aggregation
        avg_dict = fedavg(states, weights)

        # Simulated Network Wire Transfer: server sends updated global model down
        if use_fp16:
            wire_global = quantize_state_fp16(avg_dict, tied=tie_weights)
            client_recv_global = dequantize_state_fp32(wire_global, tied=tie_weights)
        else:
            client_recv_global = avg_dict

        global_model.load_state_dict(client_recv_global)

        vl = mean_val_loss(global_model, sites)
        val_curve.append(vl)
        if r in (1, 5, 10, rounds):
            print(f"  Round {r:2d}/{rounds} | Mean Held-out Normal Loss: {vl:.4f}")

    # Evaluate across all sites
    eval_results = {s.name: evaluate(global_model, s) for s in sites}
    aurocs = [eval_results[s.name]["mean"]["auroc"] for s in sites if s.attack_x.numel()]
    fprs = [eval_results[s.name]["mean"]["fpr"] for s in sites]
    recalls = [eval_results[s.name]["mean"]["recall"] for s in sites if s.attack_x.numel()]

    mean_auc = sum(aurocs) / len(aurocs)
    mean_fpr = sum(fprs) / len(fprs)
    mean_rec = sum(recalls) / len(recalls)

    print(f"  => AUROC: {mean_auc:.4f} | FPR: {mean_fpr*100:.2f}% | Attack Recall: {mean_rec*100:.1f}%\n")

    return {
        "mode": mode_label,
        "tie_weights": tie_weights,
        "use_fp16": use_fp16,
        "unique_params": unique_params,
        "bytes_per_param": bytes_per_param,
        "comm_per_round_mb": round(transfer_bytes_per_round / (1024 * 1024), 2),
        "total_comm_mb": round(total_transfer_mb, 2),
        "mean_auroc": round(mean_auc, 4),
        "mean_fpr": round(mean_fpr, 4),
        "mean_recall": round(mean_rec, 4),
        "site_eval": eval_results,
    }


def main():
    print("=" * 80)
    print(" FedSec-AI: Communication Efficiency Benchmark (Weight Tying + FP16 Wire Transfer)")
    print("=" * 80)

    # 1. Baseline: Untied, FP32
    res_base = run_efficient_fedavg(tie_weights=False, use_fp16=False)

    # 2. Weight Tying: Tied, FP32
    res_tied = run_efficient_fedavg(tie_weights=True, use_fp16=False)

    # 3. Weight Tying + FP16: Tied, FP16 wire transfer
    res_opt = run_efficient_fedavg(tie_weights=True, use_fp16=True)

    print("=" * 80)
    print(" SUMMARY: Communication Efficiency vs Detection Performance")
    print("=" * 80)
    print(f"{'Configuration':<30s}{'Parameters':<14s}{'Total Comm':<14s}{'Bandwidth Cut':<16s}{'AUROC':<10s}{'Recall'}")
    print("-" * 92)

    base_mb = res_base["total_comm_mb"]
    for r in [res_base, res_tied, res_opt]:
        saving = 100.0 * (1.0 - r["total_comm_mb"] / base_mb)
        save_str = f"-{saving:.1f}%" if saving > 0 else "0.0% (ref)"
        print(f"{r['mode']:<30s}{r['unique_params']:<14,d}{r['total_comm_mb']:<6.1f} MB     {save_str:<16s}{r['mean_auroc']:<10.4f}{r['mean_recall']*100:.1f}%")

    out_file = "results/efficiency_tied_fp16.json"
    os.makedirs("results", exist_ok=True)
    json.dump({
        "baseline_fp32": res_base,
        "tied_fp32": res_tied,
        "tied_fp16": res_opt,
    }, open(out_file, "w"), indent=2)
    print(f"\n[✓] Saved communication benchmark report -> {out_file}\n")


if __name__ == "__main__":
    main()
