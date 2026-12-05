#!/usr/bin/env python3
"""One-off pickle rewrite: boost the priority of existing prove tasks whose
conjecture statement references any invented (non-seed) concept.

Used to test the worth-tweak hypothesis on the 200-attempt matroid checkpoint:
the pickle already contains ~109 invented-vocab prove tasks that haven't been
attempted because their priority is dominated by seed-only proves. This
script multiplies their priority factor by --boost (default 3.0) and writes
to --output.

After running, resume the discovery scheduler against the new pickle. The
DiscoveryWorker change in `worker/discovery_worker.py` will keep applying
the boost to NEW conjectures created during the resume.

Usage:
    python rebalance_invented_vocab.py \\
        --pickle agenda-discovery-matroid.pkl \\
        --output agenda-discovery-matroid-boosted.pkl \\
        --domain matroid_theory \\
        --boost 3.0
"""

import argparse
import pickle
import re
import sys
from collections import Counter
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--pickle", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--domain", required=True)
    p.add_argument("--boost", type=float, default=3.0)
    args = p.parse_args()

    with args.pickle.open("rb") as f:
        d = pickle.load(f)

    # Invented "vocabulary" = concept names of kind def/op that have origin_heuristic set.
    # (Theorems and conjectures also have origin_heuristic but they aren't predicates
    # we'd "use" in another statement as vocabulary.)
    invented_names: set[str] = set()
    for o in d["objects"].values():
        if o.type != "concept":
            continue
        props = o.properties
        if props.get("domain") != args.domain:
            continue
        if props.get("kind") not in ("definition", "operation"):
            continue
        if not props.get("origin_heuristic"):
            continue
        nm = props.get("name", "")
        if nm:
            invented_names.add(nm)

    print(f"Found {len(invented_names)} invented predicates in {args.domain}")

    rebalanced = 0
    skipped_settled = 0
    skipped_seed_only = 0
    statuses_before: Counter = Counter()

    for tid, t in d["tasks"].items():
        if t.type != "prove":
            continue
        status = d["status"].get(tid)
        if status is None:
            continue
        statuses_before[str(status.work_status)] += 1

        # Don't disturb tasks that are already DONE or FAILED — their priority
        # no longer matters but we want to keep accounting clean.
        if str(status.work_status) in ("DONE", "FAILED"):
            skipped_settled += 1
            continue

        cpath = t.properties.get("concept", "")
        concept = d["objects"].get(cpath)
        if concept is None:
            continue

        stmt = concept.properties.get("lean_statement", "")
        if not any(re.search(rf'\b{re.escape(n)}\b', stmt) for n in invented_names):
            skipped_seed_only += 1
            continue

        status.priority *= args.boost
        rebalanced += 1

    print(f"Rebalanced {rebalanced} prove tasks (×{args.boost})")
    print(f"  skipped (already settled): {skipped_settled}")
    print(f"  skipped (seed-only conjecture): {skipped_seed_only}")
    print(f"  prior task statuses: {dict(statuses_before)}")

    # Write to new pickle (preserves the original)
    with args.output.open("wb") as f:
        pickle.dump(d, f)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
