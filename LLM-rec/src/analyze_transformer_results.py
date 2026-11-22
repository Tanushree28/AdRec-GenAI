# LLM-rec/src/analyze_transformer_results.py
"""
Consolidated head/tail + significance analysis for the transformer ablation
(A2, B2, B2-Gen) against popularity/random heuristic baselines.

Builds ONE eval dataset (matching the exact maxlen/trim used to train and
evaluate the models) as the single source of truth for targets and head/tail
segmentation, then joins each model's recommendations.jsonl against it by
user_id. This avoids any drift from re-running separate scripts with
different settings.

Usage (from project root):
    python LLM-rec/src/analyze_transformer_results.py
Writes: LLM-rec/outputs/metrics/transformer_analysis.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def ndcg_contribution(rank_zero_based: int) -> float:
    return 1.0 / math.log2(rank_zero_based + 2)


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    means = rng.choice(values, size=(n_boot, n), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 0) -> dict:
    """Paired bootstrap on (b - a) resampling users jointly; two-sided p-value via CI."""
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = b[idx].mean(axis=1) - a[idx].mean(axis=1)
    lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    p_two_sided = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {
        "mean_diff": float(b.mean() - a.mean()),
        "ci95": [lo, hi],
        "p_value_approx": float(min(p_two_sided, 1.0)),
        "significant_at_0.05": bool(lo > 0 or hi < 0),
    }


def summarize(hits: np.ndarray, ndcgs: np.ndarray, segments: np.ndarray) -> dict:
    out = {
        "users_evaluated": int(len(hits)),
        "hit_rate@10": float(hits.mean()),
        "ndcg@10": float(ndcgs.mean()),
        "hit_rate_ci95": bootstrap_ci(hits),
    }
    for seg in ("head", "tail"):
        mask = segments == seg
        if mask.any():
            out[f"{seg}_users"] = int(mask.sum())
            out[f"{seg}_hit_rate@10"] = float(hits[mask].mean())
            out[f"{seg}_ndcg@10"] = float(ndcgs[mask].mean())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Head/tail + significance analysis for transformer ablation.")
    parser.add_argument("--dataset-root", default=str(ROOT / "kuairec" / "data"))
    parser.add_argument("--maxlen", type=int, default=150, help="Must match the transformer training/eval maxlen.")
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--head-percent", type=float, default=0.2)
    parser.add_argument("--random-repeats", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--eval-dir", default=str(ROOT / "LLM-rec" / "outputs" / "eval_results"),
        help="Directory containing <model_key>/recommendations.jsonl for each transformer.",
    )
    parser.add_argument("--out", default=str(ROOT / "LLM-rec" / "outputs" / "metrics" / "transformer_analysis.json"))
    args = parser.parse_args()

    os.environ["KUAIREC_MATRIX"] = "big"
    from kuairec.test.dataset import prepare_eval_data
    from kuairec.train.dataset import KuaiRecEvalDataset

    data, dataset_stats, _ = prepare_eval_data(Path(args.dataset_root), maxlen=args.maxlen)
    eval_dataset = KuaiRecEvalDataset(data, maxlen=args.maxlen)
    num_items = data.num_items
    k = args.topk
    n_users = len(eval_dataset)
    print(f"users={n_users}  items={num_items - 1}  topk={k}  maxlen={args.maxlen}")

    # Head/tail from HISTORY interactions only (no target leakage), same rule as eval_baselines.py.
    pop = Counter()
    for sample in eval_dataset.samples:
        pop.update(int(i) for i in sample["seq"] if i != 0)
    ranked_items = [item for item, _ in pop.most_common()]
    n_head = max(1, int(math.ceil(len(ranked_items) * args.head_percent)))
    head_items = set(ranked_items[:n_head])
    segments = np.array(
        ["head" if int(s["target"]) in head_items else "tail" for s in eval_dataset.samples]
    )
    user_id_by_index = [data.user_inverse.get(int(s["user"]), str(s["user"])) for s in eval_dataset.samples]
    index_by_user_id = {uid: i for i, uid in enumerate(user_id_by_index)}
    print(f"head={n_head} items ({args.head_percent:.0%}); targets: "
          f"{int((segments=='head').sum())} head / {int((segments=='tail').sum())} tail")

    results: dict[str, dict] = {}
    per_user_hits: dict[str, np.ndarray] = {}

    # ── Popularity + random baselines (computed fresh against this exact eval_dataset) ──
    pop_hits = np.zeros(n_users)
    pop_ndcg = np.zeros(n_users)
    for u, sample in enumerate(eval_dataset.samples):
        seen = sample["history_items"]
        target = int(sample["target"])
        recs = []
        for item in ranked_items:
            if item not in seen:
                recs.append(item)
                if len(recs) == k:
                    break
        if target in recs:
            pop_hits[u] = 1.0
            pop_ndcg[u] = ndcg_contribution(recs.index(target))
    results["popularity"] = summarize(pop_hits, pop_ndcg, segments)
    per_user_hits["popularity"] = pop_hits

    rng = np.random.default_rng(args.seed)
    catalog = np.arange(1, num_items)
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
    results["random"] = summarize(rand_hits, rand_ndcg, segments) | {
        "note": f"averaged over {args.random_repeats} draws"
    }
    per_user_hits["random"] = rand_hits

    # ── Transformer models: join recommendations.jsonl by user_id onto this eval_dataset ──
    model_dirs = {
        "A2_ID_Transformer": "a2_id_transformer",
        "B2_LLM_Transformer": "b2_llm_transformer",
        "B2_Gen_LLM_Transformer": "b2_gen_llm_transformer",
    }
    for label, dirname in model_dirs.items():
        path = Path(args.eval_dir) / dirname / "recommendations.jsonl"
        if not path.exists():
            print(f"  (skip {label}: {path} not found)")
            continue
        hits = np.zeros(n_users)
        ndcgs = np.zeros(n_users)
        seen_users = 0
        with open(path) as f:
            for line in f:
                rec = json.loads(line)
                uid = rec["user_id"]
                if uid not in index_by_user_id:
                    continue
                idx = index_by_user_id[uid]
                seen_users += 1
                if rec.get("hit"):
                    hits[idx] = 1.0
                    rec_list = rec["recommendations"]
                    target = rec["target"]
                    if target in rec_list:
                        ndcgs[idx] = ndcg_contribution(rec_list.index(target))
        if seen_users != n_users:
            print(f"  WARNING: {label} matched {seen_users}/{n_users} users by user_id")
        results[label] = summarize(hits, ndcgs, segments)
        per_user_hits[label] = hits

    # ── Paired significance tests ──
    comparisons = [
        ("A2_ID_Transformer", "B2_LLM_Transformer"),
        ("B2_LLM_Transformer", "B2_Gen_LLM_Transformer"),
        ("A2_ID_Transformer", "B2_Gen_LLM_Transformer"),
        ("popularity", "A2_ID_Transformer"),
        ("popularity", "B2_Gen_LLM_Transformer"),
        ("random", "A2_ID_Transformer"),
    ]
    significance = {}
    for a_name, b_name in comparisons:
        if a_name in per_user_hits and b_name in per_user_hits:
            significance[f"{a_name}_vs_{b_name}"] = paired_bootstrap_diff(
                per_user_hits[a_name], per_user_hits[b_name]
            )

    out = {
        "protocol": {
            "maxlen": args.maxlen, "topk": k, "head_percent": args.head_percent,
            "num_items": num_items - 1, "users_evaluated": n_users,
        },
        "results": results,
        "significance_paired_bootstrap_hit_rate": significance,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== Hit@10 / NDCG@10 (head/tail) ===")
    for name, r in results.items():
        print(f"{name:28s} hit={r['hit_rate@10']*100:5.2f}%  ndcg={r['ndcg@10']*100:5.2f}%  "
              f"head={r.get('head_hit_rate@10', float('nan'))*100:5.2f}%  "
              f"tail={r.get('tail_hit_rate@10', float('nan'))*100:5.2f}%")

    print("\n=== Paired significance (bootstrap, hit rate) ===")
    for pair, sig in significance.items():
        flag = "*" if sig["significant_at_0.05"] else " "
        print(f"{flag} {pair:45s} diff={sig['mean_diff']*100:+.3f}pp  "
              f"CI95=[{sig['ci95'][0]*100:.3f}, {sig['ci95'][1]*100:.3f}]  p~{sig['p_value_approx']:.4f}")

    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
