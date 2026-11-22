# LLM-rec/src/eval_baselines.py
"""
Heuristic baselines (popularity / random) under the SAME leave-one-out protocol
as kuairec.test.main: last interaction held out as target, seen items masked,
top-K over the full catalog, Hit@K + NDCG@K.

Also reports head/tail segmentation (by target-item popularity) and bootstrap
95% confidence intervals, per reviewer requests.

Usage (from project root):
    python LLM-rec/src/eval_baselines.py                 # big_matrix (default)
    python LLM-rec/src/eval_baselines.py --matrix small  # small_matrix
Writes: LLM-rec/outputs/metrics/heuristic_baselines.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def ndcg_contribution(rank_zero_based: int) -> float:
    return 1.0 / math.log2(rank_zero_based + 2)


def bootstrap_ci(hits: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(hits)
    means = rng.choice(hits, size=(n_boot, n), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(per_user_hits: np.ndarray, per_user_ndcg: np.ndarray,
              segments: np.ndarray) -> dict:
    out = {
        "users_evaluated": int(len(per_user_hits)),
        "hit_rate@k": float(per_user_hits.mean()),
        "ndcg@k": float(per_user_ndcg.mean()),
        "hit_rate_ci95": bootstrap_ci(per_user_hits),
    }
    for seg in ("head", "tail"):
        mask = segments == seg
        if mask.any():
            out[f"{seg}_users"] = int(mask.sum())
            out[f"{seg}_hit_rate@k"] = float(per_user_hits[mask].mean())
            out[f"{seg}_ndcg@k"] = float(per_user_ndcg[mask].mean())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Popularity/random baselines under the model eval protocol.")
    parser.add_argument("--dataset-root", default=str(ROOT / "kuairec" / "data"))
    parser.add_argument("--matrix", choices=["small", "big"], default="big")
    parser.add_argument("--maxlen", type=int, default=100, help="Must match the trained models' maxlen.")
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--head-percent", type=float, default=0.2,
                        help="Top fraction of items by interaction count counted as 'head'.")
    parser.add_argument("--random-repeats", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=str(ROOT / "LLM-rec" / "outputs" / "metrics" / "heuristic_baselines.json"))
    args = parser.parse_args()

    os.environ["KUAIREC_MATRIX"] = args.matrix
    from kuairec.test.dataset import prepare_eval_data
    from kuairec.train.dataset import KuaiRecEvalDataset

    data, dataset_stats, _ = prepare_eval_data(Path(args.dataset_root), maxlen=args.maxlen)
    eval_dataset = KuaiRecEvalDataset(data, maxlen=args.maxlen)
    num_items = data.num_items  # includes PAD index 0
    k = args.topk
    print(f"matrix={args.matrix}  users={len(eval_dataset)}  items={num_items - 1}  topk={k}")

    # Item popularity from HISTORY interactions only (targets excluded — no leakage).
    pop = Counter()
    for sample in eval_dataset.samples:
        pop.update(int(i) for i in sample["seq"] if i != 0)

    # Head/tail: top head_percent of items by history interaction count.
    ranked_items = [item for item, _ in pop.most_common()]
    n_head = max(1, int(math.ceil(len(ranked_items) * args.head_percent)))
    head_items = set(ranked_items[:n_head])
    print(f"head = top {args.head_percent:.0%} of {len(ranked_items)} interacted items -> {n_head} items")

    n_users = len(eval_dataset)
    segments = np.array(
        ["head" if int(s["target"]) in head_items else "tail" for s in eval_dataset.samples]
    )
    print(f"targets: {int((segments == 'head').sum())} head / {int((segments == 'tail').sum())} tail")

    # ── Popularity baseline: top-K most popular items the user hasn't seen ──
    pop_hits = np.zeros(n_users)
    pop_ndcg = np.zeros(n_users)
    global_rank = ranked_items  # already sorted by popularity desc
    for u, sample in enumerate(eval_dataset.samples):
        seen = sample["history_items"]
        target = int(sample["target"])
        recs = []
        for item in global_rank:
            if item not in seen:
                recs.append(item)
                if len(recs) == k:
                    break
        if target in recs:
            pop_hits[u] = 1.0
            pop_ndcg[u] = ndcg_contribution(recs.index(target))

    # ── Random baseline: K uniform unseen items, averaged over repeats ──
    rng = np.random.default_rng(args.seed)
    catalog = np.arange(1, num_items)  # exclude PAD 0
    rand_hit_total = np.zeros(n_users)
    rand_ndcg_total = np.zeros(n_users)
    for _ in range(args.random_repeats):
        for u, sample in enumerate(eval_dataset.samples):
            seen = sample["history_items"]
            target = int(sample["target"])
            recs = []
            for item in rng.permutation(catalog):
                if int(item) not in seen:
                    recs.append(int(item))
                    if len(recs) == k:
                        break
            if target in recs:
                rand_hit_total[u] += 1.0
                rand_ndcg_total[u] += ndcg_contribution(recs.index(target))
    rand_hits = rand_hit_total / args.random_repeats
    rand_ndcg = rand_ndcg_total / args.random_repeats

    results = {
        "protocol": {
            "matrix": args.matrix, "maxlen": args.maxlen, "topk": k,
            "head_percent": args.head_percent,
            "num_items": num_items - 1, "users_evaluated": n_users,
            "analytic_random_hit_rate": float(np.mean(
                [k / (num_items - 1 - len(s["history_items"])) for s in eval_dataset.samples]
            )),
        },
        "popularity": summarize(pop_hits, pop_ndcg, segments),
        "random": summarize(rand_hits, rand_ndcg, segments)
        | {"note": f"averaged over {args.random_repeats} draws"},
        "per_user": {
            "segments": segments.tolist(),
            "popularity_hits": pop_hits.tolist(),
            "user_reids": [int(s["user"]) for s in eval_dataset.samples],
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps({key: results[key] for key in ("popularity", "random")}, indent=2))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
