"""
fed_common.py — shared helpers for the federated autoencoder experiments.

Why this file exists (the one design problem federation adds):
Drain numbers its templates in the order it first sees them, so template ID 5
at one site is not template ID 5 at another. If sites averaged embedding
tables indexed by those IDs, unrelated rows would be mixed together. Fix: map
each template's TEXT to a shared bucket with a deterministic hash, so every
site feeds the same model the same input ids without sharing a vocabulary.
  * bucket 0 stays the local UNK slot (a template never seen on this site's
    clean-normal lines), exactly as in the single-site pipeline;
  * known templates map to buckets 1..K-1.
Hash collisions among known templates merge two normal events into one symbol
(a small information loss); they cannot hide attacks, because attack-only
templates are UNK (0) locally and are never hashed.
"""
import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from typing import Dict, List

import torch

ARTIFACTS = "data/artifacts"
WINDOW_SIZE = 20

_REAL_ENGINE_RE = re.compile(r"Gecko|AppleWebKit|Trident|Edg")


def normalize_template(t: str) -> str:
    """
    Make the same event hash to the same bucket at every site.

    canonicalize_browser_duplicates() (in prepare_data.py) merges the Firefox
    and Chrome variants of a template and keeps whichever has the smaller
    Drain cluster id. That choice depends on each site's cluster numbering, so
    the SAME event can end up with a different surviving string at different
    sites. Replacing a real-browser UA with a fixed token removes that
    dependence. Non-browser UAs (curl, Hydra, ...) are left untouched.
    """
    m = re.search(r"UA (.*)$", t)
    if m:
        ua = m.group(1)
        if ua.startswith("Mozilla/5.0") and _REAL_ENGINE_RE.search(ua):
            return t[: m.start()] + "UA UA_BROWSER"
    return t


def hash_bucket(template: str, K: int) -> int:
    """Deterministic (unlike Python's hash()) bucket in 1..K-1."""
    digest = hashlib.md5(normalize_template(template).encode("utf-8")).hexdigest()
    return 1 + int(digest[:8], 16) % (K - 1)


@dataclass
class Site:
    name: str
    train_x: torch.Tensor
    val_x: torch.Tensor
    attack_x: torch.Tensor
    attack_types: List[List[str]]
    n_ambiguous: int
    known_templates: List[str] = field(default_factory=list)  # normalized strings


def _tensor(rows):
    if not rows:
        return torch.zeros((0, WINDOW_SIZE), dtype=torch.long)
    return torch.tensor(rows, dtype=torch.long)


def load_site(site: str, source: str, K: int, seed: int, train_frac: float = 1.0,
              val_frac: float = 0.1):
    prefix = f"{ARTIFACTS}/{site}_{source}"
    windows = json.load(open(f"{prefix}_windows.json"))
    templates = json.load(open(f"{prefix}_templates.json"))
    vocab = json.load(open(f"{prefix}_vocab_map.json"))  # ids seen on clean-normal lines

    known_ids = {int(k) for k in vocab}
    tid2bucket = {t: hash_bucket(templates[str(t)], K) for t in known_ids if str(t) in templates}

    def enc(w):
        return [tid2bucket.get(t, 0) for t in w["template_ids"]]

    normal = [w for w in windows if w["is_pure_normal"]]
    rng = random.Random(f"{seed}-{site}")  # same split for every method
    rng.shuffle(normal)
    if len(normal) < 2:
        raise ValueError(f"{site}/{source}: only {len(normal)} clean-normal windows")
    split = min(len(normal) - 1, max(1, int((1 - val_frac) * len(normal))))
    train, val = normal[:split], normal[split:]
    if train_frac < 1.0:
        train = train[: max(1, int(len(train) * train_frac))]

    attack = [w for w in windows if w["confirmed_types"]]
    return Site(
        name=site,
        train_x=_tensor([enc(w) for w in train]),
        val_x=_tensor([enc(w) for w in val]),
        attack_x=_tensor([enc(w) for w in attack]),
        attack_types=[w["confirmed_types"] for w in attack],
        n_ambiguous=sum(1 for w in windows if w["ambiguous"]),
        known_templates=sorted({normalize_template(templates[str(t)]) for t in tid2bucket}),
    )


def count_collisions(sites: List[Site], K: int):
    """Experiment-time diagnostic: distinct known templates across all sites
    and how many pairs of them share a bucket."""
    union = sorted({t for s in sites for t in s.known_templates})
    buckets: Dict[int, int] = {}
    for t in union:
        b = hash_bucket(t, K)
        buckets[b] = buckets.get(b, 0) + 1
    pairs = sum(c * (c - 1) // 2 for c in buckets.values())
    return len(union), pairs


# ------------------------------------------------------------------ training
def train_epochs(model, x, epochs, lr=1e-3, bs=64, gen=None):
    """Plain Adam training on mean reconstruction loss (same objective as the
    single-site script). A fresh optimizer is created per call, which is the
    usual choice for local training inside a federated round."""
    if len(x) == 0:
        return
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(x)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, bs):
            batch = x[perm[i : i + bs]]
            opt.zero_grad()
            model.reconstruction_loss(batch).backward()
            opt.step()


def fedavg(states: List[dict], weights: List[float]) -> dict:
    """Weighted average of model state dicts (FedAvg, McMahan et al. 2017)."""
    total = float(sum(weights))
    avg = {}
    for k in states[0]:
        if states[0][k].is_floating_point():
            avg[k] = sum(s[k] * (w / total) for s, w in zip(states, weights))
        else:
            avg[k] = states[0][k].clone()
    return avg


# ---------------------------------------------------------------- evaluation
def auroc(neg: torch.Tensor, pos: torch.Tensor) -> float:
    """Threshold-free separation: P(attack score > normal score), ties = 0.5."""
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).float().mean()
    eq = (pos[:, None] == neg[None, :]).float().mean()
    return float(gt + 0.5 * eq)


@torch.no_grad()
def evaluate(model, site: Site) -> dict:
    """Per scoring mode: threshold calibrated on THIS site's held-out normal
    windows only (never shared), then FPR / recall / AUROC."""
    model.eval()
    out = {}
    for mode in ("max", "mean"):
        v = model.anomaly_score(site.val_x, mode)
        reliable = len(v) >= 2
        thr = (v.mean() + 3 * v.std()).item() if reliable else v.max().item()
        res = {
            "threshold": thr,
            "threshold_reliable": reliable,
            "n_val": len(v),
            "fpr": float((v > thr).float().mean()),
            "n_attack": len(site.attack_x),
            "recall": float("nan"),
            "auroc": float("nan"),
            "per_type": {},
        }
        if len(site.attack_x):
            a = model.anomaly_score(site.attack_x, mode)
            flagged = a > thr
            res["recall"] = float(flagged.float().mean())
            res["auroc"] = auroc(v, a)
            per = {}
            for types, f in zip(site.attack_types, flagged):
                for t in types:
                    n, k = per.get(t, (0, 0))
                    per[t] = (n + 1, k + int(f))
            res["per_type"] = {t: {"windows": n, "flagged": k} for t, (n, k) in per.items()}
        out[mode] = res
    return out


@torch.no_grad()
def mean_val_loss(model, sites: List[Site]) -> float:
    model.eval()
    return float(sum(model.reconstruction_loss(s.val_x) for s in sites if len(s.val_x)) / len(sites))