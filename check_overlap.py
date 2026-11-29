"""
check_overlap.py — run this BEFORE federating a source.

Federating the autoencoder only makes sense if different sites actually share
event types. This measures, for each pair of sites, how much of site B's
clean-normal traffic consists of templates that also exist at site A.

    python check_overlap.py --source access --sites cup spiral insect onion

Reading the matrix: row = the site being covered, column = the site doing the
covering. 100% on the diagonal is expected. Roughly: ~90%+ off-diagonal means
the sites speak the same "language" and averaging has something to share;
much lower means the sites' templates differ and federation will mostly be
averaging unrelated symbols.

It prints coverage two ways: raw template strings, and after normalize_template()
(browser-UA variants collapsed). If the second is clearly higher, the
normalization is doing its job.
"""
import argparse
import json
from collections import Counter

from fed_common import ARTIFACTS, count_collisions, load_site, normalize_template


def load_counts(site, source, norm):
    prefix = f"{ARTIFACTS}/{site}_{source}"
    windows = json.load(open(f"{prefix}_windows.json"))
    templates = json.load(open(f"{prefix}_templates.json"))
    c = Counter()
    for w in windows:
        if w["is_pure_normal"]:
            for t in w["template_ids"]:
                if str(t) in templates:
                    c[norm(templates[str(t)])] += 1
    return c


def coverage_matrix(counts):
    names = list(counts)
    m = {}
    for b in names:
        total = sum(counts[b].values())
        for a in names:
            covered = sum(n for t, n in counts[b].items() if t in counts[a])
            m[(b, a)] = covered / total if total else float("nan")
    return names, m


def print_matrix(title, names, m):
    print(f"\n{title}")
    print(" " * 12 + "".join(f"{a:>10s}" for a in names))
    for b in names:
        print(f"{b:<12s}" + "".join(f"{100 * m[(b, a)]:9.1f}%" for a in names))
    off = [m[(b, a)] for b in names for a in names if a != b]
    avg = sum(off) / len(off) if off else float("nan")
    print(f"average off-diagonal coverage: {100 * avg:.1f}%")
    return avg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--sites", nargs="+", required=True)
    ap.add_argument("--K", type=int, default=4096)
    args = ap.parse_args()

    raw = {s: load_counts(s, args.source, lambda t: t) for s in args.sites}
    norm = {s: load_counts(s, args.source, normalize_template) for s in args.sites}
    names, m_raw = coverage_matrix(raw)
    _, m_norm = coverage_matrix(norm)
    print(f"=== template overlap, source = {args.source} ===")
    a_raw = print_matrix("raw template strings", names, m_raw)
    a_norm = print_matrix("after normalize_template() (this is what hashing uses)", names, m_norm)

    # worst pair, with the templates that are missing
    worst = min(((b, a) for b in names for a in names if a != b), key=lambda p: m_norm[p])
    b, a = worst
    missing = [(t, n) for t, n in norm[b].most_common() if t not in norm[a]][:5]
    print(f"\nworst pair: {b} covered by {a} = {100 * m_norm[worst]:.1f}%")
    if missing:
        total = sum(norm[b].values())
        print(f"most frequent {b} templates that do NOT exist at {a}:")
        for t, n in missing:
            print(f"  {100 * n / total:5.1f}% of {b}'s traffic: {t[:120]}")

    sites = [load_site(s, args.source, args.K, 42) for s in args.sites]
    n_union, pairs = count_collisions(sites, args.K)
    print(f"\nK={args.K}: {n_union} distinct known templates across sites, "
          f"{pairs} colliding pair(s) in the hash table")
    print(f"\nsummary: raw {100 * a_raw:.1f}% -> normalized {100 * a_norm:.1f}% average cross-site coverage")


if __name__ == "__main__":
    main()