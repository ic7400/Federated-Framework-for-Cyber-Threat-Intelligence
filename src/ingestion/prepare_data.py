"""
prepare_data.py — builds windows from a real (log, labels) pair.

Usage:
    python prepare_data.py --data access.log --labels access-labels.log --name access

Design decisions (each found necessary by testing on real AIT-LDS data):

1. URL decomposition & Syslog header stripping:
   - Apache access lines: cram method+path+query into one space-containing quoted field,
     which Drain collapses. We split method/path/query/protocol/status/UA into separate tokens.
   - Syslog/auth lines: strip "Mon DD HH:MM:SS host" prefix before Drain so timestamps
     and hostnames don't become template literals and hurt cross-site federated overlap.

2. Two ground-truth columns. AIT labels every line twice: column 1 is time-based;
   column 2 is content-based. A line is a CONFIRMED attack only if both columns agree
   on the same non-zero label. Lines where only column 1 fires are "ambiguous" and
   are excluded from evaluation.

3. Drain is fit on ALL lines (it is only a structural parser). The autoencoder's
   VOCABULARY is restricted to templates seen on clean normal lines (both columns '0');
   anything else maps to the UNK slot (index 0).
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, "src/ingestion")
from anonymizer import anonymize_line
from preprocessor import build_template_miner, save_miner

WINDOW_SIZE = 20
STRIDE = 20

_ACCESS_RE = re.compile(
    r'^(?P<ip>\S+) \S+ \S+ \[(?P<ts>[^\]]+)\] "(?P<method>\S+) (?P<path>\S*) (?P<proto>[^"]+)" '
    r'(?P<status>\d+|-) (?P<size>\d+|-) "(?P<referer>[^"]*)" "(?P<ua>[^"]*)"'
)

# Standard syslog RFC 3164 timestamp + hostname prefix: e.g. "Feb 29 00:00:12 mail-0 "
_SYSLOG_HEADER_RE = re.compile(r"^[A-Z][a-z]{2}\s+\d+\s+\d{2}:\d{2}:\d{2}\s+\S+\s+")

# A genuine browser always declares a real rendering engine. Tools that spoof
# a browser-ish UA (Hydra's "Mozilla/5.0 (Hydra)") don't bother faking that
# detail, so this cleanly separates "real browser" from "everything else"
# without having to special-case each tool by name.
_REAL_ENGINE_RE = re.compile(r"Gecko|AppleWebKit|Trident|Edg")


def bucket_ua(ua: str) -> str:
    """
    Collapse the two legitimate browsers (Firefox, Chrome/HeadlessChrome) into
    one UA_BROWSER token, since their exact version strings were fragmenting
    otherwise-identical normal requests into duplicate templates (15 pairs,
    91->75 templates, found by inspecting the real access.log templates).
    Anything that ISN'T a real browser (Hydra, curl, python-requests, "-")
    is left untouched — that's exactly the signal that caught Hydra's and
    the reverse shell's distinctive UAs in the first place.
    """
    if not ua or ua == "-":
        return "UA_NONE"
    if ua.startswith("Mozilla/5.0") and _REAL_ENGINE_RE.search(ua):
        return "UA_BROWSER"
    return ua


def decompose_access_line(masked_line: str) -> str:
    """
    Expose method/path/query sub-tokens to Drain instead of one opaque field.

    Note: the UA is passed through UNCHANGED here (not bucketed) — Drain sees
    the real UA string. Bucketing was tried at this stage first and broke
    detection: collapsing the two browsers' UAs shrank how much text differs
    between lines in general, which made Drain's similarity scoring more
    lenient across the board, not just for the browser/browser duplicates it
    was meant to fix — a reverse-shell request with a rare "curl/7.58.0" UA
    got silently merged into a generic normal-traffic cluster shared by 6,226
    normal windows. Deduplication is done AFTER parsing instead — see
    canonicalize_browser_duplicates() — which only touches template pairs
    confirmed to differ by nothing but two known-browser UAs, so it can never
    touch a rare UA like curl's by construction.
    """
    m = _ACCESS_RE.search(masked_line)
    if not m:
        return masked_line
    raw_path = m.group("path")
    path, query = raw_path.split("?", 1) if "?" in raw_path else (raw_path, "")
    path_tokens = " ".join(t for t in path.split("/") if t)
    query_tokens = " ".join(re.split(r"[&=+]", query)) if query else ""
    return (
        f'{m.group("method")} PATH {path_tokens} QUERY {query_tokens} '
        f'PROTO {m.group("proto")} STATUS {m.group("status")} UA {m.group("ua")}'
    )


def strip_syslog_header(line: str) -> str:
    """Strip RFC 3164 'Mon DD HH:MM:SS host' prefix so dates/hostnames don't become templates."""
    return _SYSLOG_HEADER_RE.sub("", line)


_STRIP_UA_RE = re.compile(r"UA .*$")


def canonicalize_browser_duplicates(final_templates: dict) -> dict:
    """
    Post-hoc merge: group templates that are identical except for the UA
    tail, but ONLY when every UA in the group is a confirmed real browser
    (bucket_ua() returns UA_BROWSER for all of them). Returns
    {original_template_id: canonical_template_id}. Anything involving a
    non-browser UA (curl, Hydra, python-requests, "-", or anything
    ambiguous) is left mapped to itself — never merged — by construction,
    regardless of what Drain's clustering happens to do.
    """
    groups = {}
    for tid, tmpl in final_templates.items():
        ua_match = re.search(r"UA (.*)$", tmpl)
        ua = ua_match.group(1) if ua_match else ""
        if bucket_ua(ua) != "UA_BROWSER":
            continue  # never eligible for merging
        key = _STRIP_UA_RE.sub("UA <UA>", tmpl)
        groups.setdefault(key, []).append(tid)

    canonical = {tid: tid for tid in final_templates}  # default: map to self
    for key, ids in groups.items():
        if len(ids) > 1:
            rep = min(ids, key=int)  # smallest id in the group becomes canonical
            for tid in ids:
                canonical[tid] = rep
    return canonical


def load_and_parse(data_path: str, labels_path: str):
    miner = build_template_miner()
    template_ids, col1, col2 = [], [], []
    with open(data_path, "r", encoding="utf-8", errors="replace") as fd, open(
        labels_path, "r", encoding="utf-8", errors="replace"
    ) as fl:
        for data_line, label_line in zip(fd, fl):
            masked = anonymize_line(data_line)
            # Try Apache access decomposition first
            processed = decompose_access_line(masked)
            if processed == masked:
                # Not an access line: strip syslog/auth header if present
                processed = strip_syslog_header(masked)
            template_ids.append(miner.add_log_message(processed)["cluster_id"])
            parts = label_line.strip().split(",")
            col1.append(parts[0])
            col2.append(parts[1] if len(parts) > 1 else "0")
    final_templates = {c.cluster_id: c.get_template() for c in miner.drain.clusters}

    # merge confirmed browser/browser duplicate templates (post-hoc, safe —
    # see canonicalize_browser_duplicates docstring for why this isn't done
    # by changing what Drain sees)
    canonical_map = canonicalize_browser_duplicates(final_templates)
    template_ids = [canonical_map[tid] for tid in template_ids]
    final_templates = {tid: tmpl for tid, tmpl in final_templates.items() if canonical_map[tid] == tid}

    return template_ids, col1, col2, final_templates, miner


def make_windows(template_ids, col1, col2, window_size=WINDOW_SIZE, stride=STRIDE):
    windows = []
    for i in range(0, len(template_ids) - window_size + 1, stride):
        seg1, seg2 = col1[i : i + window_size], col2[i : i + window_size]
        confirmed_positions = [p for p, (a, b) in enumerate(zip(seg1, seg2)) if a != "0" and a == b]
        confirmed_types = sorted({seg1[p] for p in confirmed_positions})
        any_label = any(a != "0" or b != "0" for a, b in zip(seg1, seg2))
        windows.append(
            {
                "start": i,
                "end": i + window_size,
                "template_ids": template_ids[i : i + window_size],
                "is_pure_normal": not any_label,
                "confirmed_types": confirmed_types,
                "confirmed_positions": confirmed_positions,
                "ambiguous": bool(any_label and not confirmed_types),
            }
        )
    return windows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--name", default="access", help="prefix for files written to data/artifacts/")
    args = ap.parse_args()

    print(f"Parsing {args.data} (~1-2 min per 150k lines)...")
    tids, c1, c2, templates, miner = load_and_parse(args.data, args.labels)
    print(f"Parsed {len(tids)} lines into {len(templates)} templates.")

    windows = make_windows(tids, c1, c2)
    n_norm = sum(w["is_pure_normal"] for w in windows)
    n_conf = sum(bool(w["confirmed_types"]) for w in windows)
    n_amb = sum(w["ambiguous"] for w in windows)
    print(f"{len(windows)} windows: {n_norm} clean-normal | {n_conf} content-confirmed attack | "
          f"{n_amb} ambiguous (time-label only, excluded from evaluation)")

    normal_tids = {t for t, a, b in zip(tids, c1, c2) if a == "0" and b == "0"}
    vocab_map = {tid: i + 1 for i, tid in enumerate(sorted(normal_tids))}  # 0 = UNK
    print(f"Autoencoder vocabulary: {len(vocab_map)} templates (+1 UNK slot)")

    out = f"data/artifacts/{args.name}"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_miner(miner, f"{out}_drain_miner.pkl")
    json.dump({str(k): v for k, v in vocab_map.items()}, open(f"{out}_vocab_map.json", "w"))
    json.dump(windows, open(f"{out}_windows.json", "w"))
    json.dump({str(k): v for k, v in templates.items()}, open(f"{out}_templates.json", "w"))
    print(f"Saved artifacts -> {out}_*.json / .pkl")


if __name__ == "__main__":
    main()
