"""
prepare_all.py — run prepare_data.py for every (site, source) in sites.json.

Usage (from the project root):
    python prepare_all.py                 # skips anything already prepared
    python prepare_all.py --force         # redo everything
    python prepare_all.py --sources access auth

Artifacts are written as data/artifacts/<site>_<source>_*.json / .pkl, which is
the naming fed_autoencoder.py and check_overlap.py expect.
"""
import argparse
import json
import os
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="sites.json")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--sources", nargs="*", default=None)
    args = ap.parse_args()

    cfg = json.load(open(args.config))
    os.makedirs("data/artifacts", exist_ok=True)
    done = skipped = missing = 0
    for site, sources in cfg.items():
        for source, paths in sources.items():
            if args.sources and source not in args.sources:
                continue
            name = f"{site}_{source}"
            if not (os.path.exists(paths["data"]) and os.path.exists(paths["labels"])):
                print(f"[missing] {name}: check paths in {args.config}")
                missing += 1
                continue
            if os.path.exists(f"data/artifacts/{name}_windows.json") and not args.force:
                print(f"[skip]    {name}: already prepared (use --force to redo)")
                skipped += 1
                continue
            print(f"[run]     {name}")
            subprocess.run(
                [sys.executable, "src/ingestion/prepare_data.py", "--data", paths["data"],
                 "--labels", paths["labels"], "--name", name],
                check=True,
            )
            done += 1
    print(f"\nprepared {done}, skipped {skipped}, missing {missing}")


if __name__ == "__main__":
    main()