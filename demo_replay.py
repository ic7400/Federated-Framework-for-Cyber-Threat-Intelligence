"""
demo_replay.py — End-to-End SOC Triage, Explanation, and Response Replay.

Complete FedSec-AI Pipeline:
1. Window Selection: held-out windows from specified site & source.
2. Federated Autoencoder: calculates reconstruction loss vs. site's private threshold.
3. Federated Classifier Head: predicts MITRE ATT&CK tactic with confidence-based abstention.
4. SLM Explainer: threat hypothesis generation & MITRE technique mapping.
5. SOAR Engine: local de-anonymization & dry-run containment playbook generation.

Usage:
    python demo_replay.py --site cup --source access --n 10
    python demo_replay.py --site spiral --source access --n 8 --stream
"""
import argparse
import copy
import json
import os
import random
import sys
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

sys.path.insert(0, "src/ingestion")
sys.path.insert(0, "src/models")
sys.path.insert(0, "src/explanation")
sys.path.insert(0, "src/soar")

from autoencoder import LogAutoencoder
from fed_classifier import (
    CLASS_MAP,
    CLASS_NAMES,
    UNKNOWN_CLASS,
    ClassifierHead,
    hash_feature_bucket,
)
from fed_common import (
    ARTIFACTS,
    WINDOW_SIZE,
    hash_bucket,
    normalize_template,
)
from slm_explainer import SLMExplainer
from soar_engine import SOAREngine


def compute_site_threshold(model: LogAutoencoder, site: str, source: str, K: int, scoring_mode: str = "max") -> float:
    """Calibrate site's private detection threshold (mean + 3*std) on held-out clean-normal windows."""
    prefix = f"{ARTIFACTS}/{site}_{source}"
    windows = json.load(open(f"{prefix}_windows.json"))
    templates = json.load(open(f"{prefix}_templates.json"))
    vocab = json.load(open(f"{prefix}_vocab_map.json"))

    known_ids = {int(k) for k in vocab}
    tid2bucket = {t: hash_bucket(templates[str(t)], K) for t in known_ids if str(t) in templates}

    normal = [w for w in windows if w.get("is_pure_normal")]
    rng = random.Random(f"42-{site}")
    rng.shuffle(normal)
    val = normal[int(0.9 * len(normal)):]  # 10% held-out val

    model.eval()
    with torch.no_grad():
        rows = [[tid2bucket.get(t, 0) for t in w["template_ids"]] for w in val]
        x_val = torch.tensor(rows, dtype=torch.long)
        scores = model.anomaly_score(x_val, mode=scoring_mode)
    thr = (scores.mean() + 3.0 * scores.std(unbiased=False)).item()
    return thr


def extract_classifier_features(window_templates: List[str], K: int = 2048) -> torch.Tensor:
    """Construct normalized bag-of-templates histogram vector for the classifier head."""
    hist = torch.zeros(K, dtype=torch.float32)
    for t in window_templates:
        b = hash_feature_bucket(t, K)
        hist[b] += 1.0
    total = hist.sum()
    if total > 0:
        hist /= total
    return hist.unsqueeze(0)


def main():
    ap = argparse.ArgumentParser(description="FedSec-AI End-to-End SOC Replay Pipeline")
    ap.add_argument("--site", default="cup", choices=["cup", "insect", "onion", "spiral"])
    ap.add_argument("--source", default="access", choices=["access", "auth", "syslog"])
    ap.add_argument("--n", type=int, default=10, help="Number of windows to evaluate in replay")
    ap.add_argument("--mode", default="mixed", choices=["mixed", "attacks_only", "normal_only"],
                    help="Window sample mixture for replay")
    ap.add_argument("--scoring", default="mean", choices=["max", "mean"], help="Autoencoder pooling mode")
    ap.add_argument("--K_ae", type=int, default=4096, help="Autoencoder hash buckets")
    ap.add_argument("--K_clf", type=int, default=2048, help="Classifier hash buckets")
    ap.add_argument("--conf_threshold", type=float, default=0.70, help="Classifier abstention threshold")
    ap.add_argument("--autoencoder_model", default=None, help="Custom path to autoencoder weights")
    ap.add_argument("--classifier_model", default=None, help="Custom path to classifier weights")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print("=" * 80)
    print(" " * 20 + "FedSec-AI: Autonomous SOC Defense Engine")
    print("=" * 80)
    print(f"Target Environment: Site [{args.site.upper()}] | Log Stream [{args.source.upper()}]")
    print(f"Scoring Mode: {args.scoring}-pooling | Replay Windows: {args.n} ({args.mode})")
    print("-" * 80)

    # 1. Load Site Artifacts
    prefix = f"{ARTIFACTS}/{args.site}_{args.source}"
    windows_path = f"{prefix}_windows.json"
    templates_path = f"{prefix}_templates.json"
    vocab_path = f"{prefix}_vocab_map.json"

    if not os.path.exists(windows_path):
        sys.exit(f"Artifacts missing for {args.site}_{args.source}. Run prepare_all.py first.")

    windows = json.load(open(windows_path))
    templates = json.load(open(templates_path))
    vocab = json.load(open(vocab_path))
    known_ids = {int(k) for k in vocab}
    tid2bucket = {t: hash_bucket(templates[str(t)], args.K_ae) for t in known_ids if str(t) in templates}

    # 2. Load Autoencoder Model & Calibrate Private Threshold
    ae_model = LogAutoencoder(vocab_size=args.K_ae, window_size=WINDOW_SIZE, d_model=64, bottleneck_dim=32)
    ae_weights = args.autoencoder_model or f"models/fed_{args.source}_global.pt"
    if os.path.exists(ae_weights):
        ae_model.load_state_dict(torch.load(ae_weights, map_location="cpu"))
        print(f"[✓] Loaded Federated Autoencoder weights -> {ae_weights}")
    else:
        print(f"[!] {ae_weights} not found. Running with initialized weights for demonstration.")

    site_threshold = compute_site_threshold(ae_model, args.site, args.source, args.K_ae, scoring_mode=args.scoring)
    print(f"[✓] Private Anomaly Threshold ({args.site}): {site_threshold:.4f} (mean+3σ calibrated on clean val)")

    # 3. Load Federated Classifier Model
    clf_model = ClassifierHead(in_features=args.K_clf, hidden_dim=64, num_classes=4)
    # Prefer held-out model (guaranteeing zero-shot cross-org evaluation) if available
    clf_weights = args.classifier_model
    if not clf_weights:
        heldout_path = f"models/classifier_{args.source}_heldout_{args.site}.pt"
        global_path = f"models/classifier_{args.source}_global.pt"
        clf_weights = heldout_path if os.path.exists(heldout_path) else global_path

    if os.path.exists(clf_weights):
        clf_model.load_state_dict(torch.load(clf_weights, map_location="cpu"))
        print(f"[✓] Loaded Federated Classifier weights -> {clf_weights}")
    else:
        print(f"[!] Classifier weights not found at {clf_weights}. Initialized head active.")

    clf_model.eval()

    # 4. Initialize Explanation Layer and SOAR Engine
    explainer = SLMExplainer()
    soar = SOAREngine(sites_config_path="sites.json")
    print("[✓] Initialized Small Language Model (SLM) & SOAR Response Engine\n")

    # 5. Select Replay Windows
    normal_windows = [w for w in windows if w.get("is_pure_normal")]
    attack_windows = [w for w in windows if w.get("confirmed_types")]

    rng = random.Random(args.seed)
    selected_windows = []
    if args.mode == "attacks_only":
        selected_windows = rng.sample(attack_windows, min(args.n, len(attack_windows)))
    elif args.mode == "normal_only":
        selected_windows = rng.sample(normal_windows, min(args.n, len(normal_windows)))
    else:
        # Realistic stream: 60% attacks, 40% normal (or available balance)
        n_atk = min(len(attack_windows), max(1, int(args.n * 0.6)))
        n_norm = min(len(normal_windows), args.n - n_atk)
        chosen_atk = rng.sample(attack_windows, n_atk) if attack_windows else []
        chosen_norm = rng.sample(normal_windows, n_norm) if normal_windows else []
        selected_windows = chosen_atk + chosen_norm
        rng.shuffle(selected_windows)

    # 6. Stream Execution Loop
    incident_reports = []
    stats = {
        "total": len(selected_windows),
        "flagged": 0,
        "clean": 0,
        "true_positives": 0,
        "false_positives": 0,
        "true_negatives": 0,
        "false_negatives": 0,
        "classes": {name: 0 for name in CLASS_NAMES},
        "slm_routed": 0,
    }
    stats["classes"]["Unknown / Abstained"] = 0

    print("=" * 80)
    print(" " * 28 + "STREAM REPLAY ENGAGED")
    print("=" * 80)

    for idx, win in enumerate(selected_windows, 1):
        is_attack = bool(win.get("confirmed_types"))
        gt_types = win.get("confirmed_types", [])
        gt_str = f"ATTACK ({', '.join(gt_types)})" if is_attack else "BENIGN"

        print(f"\n▶ [EVENT WINDOW #{idx:02d}] Lines {win['start']}-{win['end']} | Ground Truth: {gt_str}")

        # Step 1: Federated Autoencoder Anomaly Scoring
        row = [tid2bucket.get(t, 0) for t in win["template_ids"]]
        x_ae = torch.tensor([row], dtype=torch.long)
        with torch.no_grad():
            pos_losses = ae_model.position_losses(x_ae).squeeze(0)
            score = pos_losses.max().item() if args.scoring == "max" else pos_losses.mean().item()

        is_flagged = score > site_threshold
        status_tag = "🔴 [ANOMALOUS]" if is_flagged else "🟢 [NORMAL]"
        print(f"  ├─ Step 1 (Autoencoder): Loss = {score:.4f} (Threshold: {site_threshold:.4f}) -> {status_tag}")

        if not is_flagged:
            stats["clean"] += 1
            if is_attack:
                stats["false_negatives"] += 1
            else:
                stats["true_negatives"] += 1
            print("  └─ Status: Window accepted as clean traffic. Passing to next window.")
            continue

        stats["flagged"] += 1
        if is_attack:
            stats["true_positives"] += 1
        else:
            stats["false_positives"] += 1

        # Pinpoint top loss rows
        top_loss_indices = torch.topk(pos_losses, k=min(3, WINDOW_SIZE)).indices.tolist()

        # Step 2: Federated Classifier Alert Triage
        win_templates = [templates.get(str(t), "") for t in win["template_ids"]]
        feat = extract_classifier_features(win_templates, K=args.K_clf)
        with torch.no_grad():
            preds, confs, probs = clf_model.predict(feat, confidence_threshold=args.conf_threshold)

        pred_class_idx = preds.item()
        confidence = confs.item()

        if pred_class_idx == UNKNOWN_CLASS:
            triage_name = "Unknown / Abstained"
            stats["classes"]["Unknown / Abstained"] += 1
            stats["slm_routed"] += 1
            clf_status = f"ABSTAINED ({confidence*100:.1f}% < {args.conf_threshold*100:.0f}%) -> Route to SLM"
        else:
            triage_name = CLASS_NAMES[pred_class_idx]
            stats["classes"][triage_name] += 1
            clf_status = f"{triage_name} ({confidence*100:.1f}% confidence)"

        print(f"  ├─ Step 2 (Classifier Triage): {clf_status}")

        # Step 3: Explanation Layer (SLM)
        # Explainer runs on all flagged windows or whenever triaged as Exploit / Unknown
        raw_lines = soar.get_raw_lines(args.site, args.source, win["start"], win["end"])
        explanation = explainer.explain_window(
            site=args.site,
            source=args.source,
            window=win,
            raw_lines=raw_lines,
            top_loss_indices=top_loss_indices,
            classifier_pred=triage_name,
        )

        tech_id = explanation.get("mitre_technique", "T1000")
        tech_name = explanation.get("mitre_technique_name", "Uncategorized")
        hypothesis = explanation.get("threat_hypothesis", "N/A")
        engine_backend = explanation.get("engine", "SLM")

        print(f"  ├─ Step 3 (SLM Explanation via {engine_backend}):")
        print(f"  │    MITRE Technique: {tech_id} - {tech_name}")
        print(f"  │    Hypothesis: {hypothesis}")

        # Step 4: SOAR Dry-Run Playbook Generation
        incident_id = f"INC-{args.site.upper()}-{win['start']:06d}"
        report = soar.create_incident_report(
            incident_id=incident_id,
            site=args.site,
            source=args.source,
            window=win,
            triage_class=triage_name,
            anomaly_score=score,
            threshold=site_threshold,
            explanation=explanation,
        )
        incident_reports.append(report)

        ent = report["entities"]
        playbook_cmds = [cmd for cmd in report["dry_run_playbook"] if not cmd.startswith("#") and cmd.strip()]

        print(f"  └─ Step 4 (SOAR Response: {report['severity']}):")
        print(f"       Extracted Attacker IPs: {ent['attacker_ips'] or 'None'}")
        print(f"       Extracted URIs: {ent['accessed_uris'][:3] or 'None'}")
        print(f"       Containment Actions ({len(playbook_cmds)} dry-run commands emitted):")
        for cmd in playbook_cmds[:3]:
            print(f"         $ {cmd}")
        if len(playbook_cmds) > 3:
            print(f"         ... and {len(playbook_cmds)-3} more commands (see incident report)")

    # 7. Final Summary
    print("\n" + "=" * 80)
    print(" " * 28 + "REPLAY SUMMARY & AUDIT")
    print("=" * 80)
    print(f"Total Windows Evaluated:   {stats['total']}")
    print(f"Anomalies Flagged:         {stats['flagged']} / {stats['total']}")
    n_atk = stats['true_positives'] + stats['false_negatives']
    recall_str = f"{stats['true_positives']}/{n_atk} ({stats['true_positives']/n_atk*100:.1f}%)" if n_atk else "N/A (no attack windows in sample)"
    print(f"Attack Recall:             {recall_str}")
    n_norm = stats['true_negatives'] + stats['false_positives']
    fpr_str = f"{stats['false_positives']}/{n_norm} ({stats['false_positives']/n_norm*100:.1f}%)" if n_norm else "N/A (no normal windows in sample)"
    print(f"False Positive Rate:       {fpr_str}")
    print("\nTriage Classifier Distribution:")
    for c_name, count in stats["classes"].items():
        print(f"  - {c_name:<26s}: {count:2d}")
    print(f"\nIncidents Generated:       {len(incident_reports)}")
    print(f"SLM Explanations Emitted:  {len(incident_reports)} (Routed from low-conf/triage: {stats['slm_routed']})")

    # Save replay audit log
    out_dir = "results"
    os.makedirs(out_dir, exist_ok=True)
    replay_out = f"{out_dir}/replay_{args.site}_{args.source}.json"
    json.dump({"stats": stats, "incidents": incident_reports}, open(replay_out, "w"), indent=2)
    print(f"[✓] Saved complete SOC incident package -> {replay_out}\n")


if __name__ == "__main__":
    main()
