"""
fed_autoencoder.py — does federating the autoencoder help?

Trains the SAME model (same init, same data splits) three ways and evaluates
each at every site:
  local     each site trains alone on its own normal windows
  central   all sites' normal windows pooled (upper bound; breaks the privacy
            premise, so it is a reference, not a deployable option)
  fed       FedAvg: each round every site trains locally from the global
            weights, the server averages the results (weighted by data size)

Raw logs never move in `fed`: only model weights are averaged. Thresholds are
calibrated per site from that site's own held-out normal windows and are never
shared. This is a single-process SIMULATION of FedAvg (same math as a Flower
deployment, without the network layer).

    python fed_autoencoder.py --source access --sites cup spiral insect onion
    python fed_autoencoder.py --source access --sites ... --train_frac 0.1   # data-scarcity test

Metrics per site and scoring mode (max / mean pooling):
  AUROC   threshold-free: how well attack windows outscore normal windows
  FPR     false-positive rate at the site's own mean+3*std threshold
  recall  confirmed-attack windows flagged at that threshold
"""
import argparse
import copy
import json
import os
import sys

import torch

sys.path.insert(0, "src/ingestion")
sys.path.insert(0, "src/models")
from autoencoder import LogAutoencoder  # noqa: E402
from fed_common import (WINDOW_SIZE, count_collisions, evaluate, fedavg,  # noqa: E402
                        load_site, mean_val_loss, train_epochs)


def new_model(K):
    return LogAutoencoder(vocab_size=K, window_size=WINDOW_SIZE, d_model=64, bottleneck_dim=32)


def fmt(res):
    if res["n_attack"] == 0:
        return f"  n/a / {100 * res['fpr']:4.1f}% /  n/a"
    return f"{res['auroc']:.3f} / {100 * res['fpr']:4.1f}% / {100 * res['recall']:3.0f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--sites", nargs="+", required=True)
    ap.add_argument("--K", type=int, default=4096, help="shared hash buckets (incl. UNK=0)")
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--local_epochs", type=int, default=1)
    ap.add_argument("--train_frac", type=float, default=1.0,
                    help="use only this fraction of each site's training windows (data-scarcity test)")
    ap.add_argument("--val_frac", type=float, default=0.1,
                    help="share of clean-normal windows held out per site for threshold calibration; "
                         "raise it (e.g. 0.3) for tiny sources like auth")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--methods", nargs="+", default=["local", "central", "fed"])
    ap.add_argument("--cold_start", default=None,
                    help="site name to hold out from training (train on other sites, evaluate on all)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--save_global", action="store_true",
                    help="save final federated global model weights to models/")
    args = ap.parse_args()

    epochs = args.rounds * args.local_epochs  # same training budget per site
    sites = []
    for s in args.sites:
        try:
            sites.append(load_site(s, args.source, args.K, args.seed, args.train_frac, args.val_frac))
        except (ValueError, FileNotFoundError) as e:
            print(f"[skip] {s}: {e}")
    if len(sites) < 2:
        sys.exit("need at least 2 usable sites to compare federated vs local")

    print(f"=== {args.source}: {len(sites)} sites, K={args.K}, rounds={args.rounds} x "
          f"{args.local_epochs} local epoch(s), train_frac={args.train_frac} ===")
    print(f"{'site':<10s}{'train':>7s}{'val':>6s}{'attack':>8s}{'ambig.':>8s}")
    for s in sites:
        print(f"{s.name:<10s}{len(s.train_x):7d}{len(s.val_x):6d}{len(s.attack_x):8d}{s.n_ambiguous:8d}")
    n_union, pairs = count_collisions(sites, args.K)
    print(f"{n_union} distinct known templates across sites, {pairs} hash-colliding pair(s)\n")

    torch.manual_seed(args.seed)
    init_state = copy.deepcopy(new_model(args.K).state_dict())

    train_sites = [s for s in sites if s.name != args.cold_start] if args.cold_start else sites
    if args.cold_start:
        print(f"*** Cold-start mode active: training on {[s.name for s in train_sites]}, evaluating on all ***\n")

    def fresh():
        m = new_model(args.K)
        m.load_state_dict(copy.deepcopy(init_state))
        return m

    results, curve = {}, []

    if "local" in args.methods:
        print("--- local-only ---")
        results["local"] = {}
        for s in sites:
            m = fresh()
            g = torch.Generator().manual_seed(args.seed)
            train_epochs(m, s.train_x, epochs, gen=g)
            results["local"][s.name] = evaluate(m, s)
            print(f"  trained {s.name}")

    if "central" in args.methods:
        print("--- centralized (pooled) ---")
        m = fresh()
        pooled = torch.cat([s.train_x for s in train_sites])
        g = torch.Generator().manual_seed(args.seed)
        train_epochs(m, pooled, epochs, gen=g)
        results["central"] = {s.name: evaluate(m, s) for s in sites}

    if "fed" in args.methods:
        print("--- federated (FedAvg) ---")
        global_model = fresh()
        for r in range(1, args.rounds + 1):
            states, weights = [], []
            for s in train_sites:
                local = copy.deepcopy(global_model)
                g = torch.Generator().manual_seed(args.seed * 1000 + r)
                train_epochs(local, s.train_x, args.local_epochs, gen=g)
                states.append(local.state_dict())
                weights.append(len(s.train_x))
            global_model.load_state_dict(fedavg(states, weights))
            vl = mean_val_loss(global_model, train_sites)
            curve.append(vl)
            if r == 1 or r % 3 == 0 or r == args.rounds:
                print(f"  round {r:2d}/{args.rounds}  mean held-out normal loss {vl:.4f}")
        results["fed"] = {s.name: evaluate(global_model, s) for s in sites}
        if args.save_global:
            import os as _os
            _os.makedirs("models", exist_ok=True)
            cs_tag = f"_cold{args.cold_start}" if args.cold_start else ""
            gpath = f"models/fed_{args.source}{cs_tag}_global.pt"
            import torch as _torch
            _torch.save(global_model.state_dict(), gpath)
            print(f"  saved global model weights -> {gpath}")

    methods = [m for m in ("local", "central", "fed") if m in results]
    for mode in ("max", "mean"):
        print(f"\n=== {mode}-pooled scoring: AUROC / FPR / recall (threshold = site's own mean+3*std) ===")
        print(f"{'site':<10s}" + "".join(f"{m:>26s}" for m in methods))
        for s in sites:
            print(f"{s.name:<10s}" + "".join(f"{fmt(results[m][s.name][mode]):>26s}" for m in methods))
        for m in methods:
            aucs = [results[m][s.name][mode]["auroc"] for s in sites if s.attack_x.numel()]
            fprs = [results[m][s.name][mode]["fpr"] for s in sites]
            a = f"{sum(aucs) / len(aucs):.3f}" if aucs else "n/a"
            print(f"  mean over sites [{m}]: AUROC {a} | FPR {100 * sum(fprs) / len(fprs):.2f}%")
    unreliable = [s.name for s in sites if len(s.val_x) < 10]
    if unreliable:
        print(f"\nNOTE: {unreliable} have <10 held-out normal windows. Thresholds AND AUROC for those "
              "sites are only indicative (they are compared against too few normal scores); "
              "raise --val_frac or lean on the pooled/mean-over-sites numbers.")

    os.makedirs("results", exist_ok=True)
    base_tag = args.tag or f"K{args.K}_r{args.rounds}_f{args.train_frac}"
    if args.cold_start and not args.tag:
        base_tag = base_tag + f"_cold{args.cold_start}"
    tag = base_tag
    out = f"results/fed_{args.source}_{tag}.json"
    json.dump({"config": vars(args), "round_val_loss": curve, "results": results,
               "sites": {s.name: {"train": len(s.train_x), "val": len(s.val_x),
                                  "attack": len(s.attack_x)} for s in sites}},
              open(out, "w"), indent=2)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()