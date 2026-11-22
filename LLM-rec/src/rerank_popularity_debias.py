# LLM-rec/src/rerank_popularity_debias.py
"""
Inference-time popularity debiasing: rerank each model's raw scores by
subtracting lambda * log(1 + item_popularity) before taking top-K, and sweep
lambda to see whether tail-item Hit@10 improves without destroying overall
accuracy. No retraining involved — reuses the already-trained checkpoints.

Usage (from project root):
    python LLM-rec/src/rerank_popularity_debias.py
Writes: LLM-rec/outputs/metrics/popularity_debias_sweep.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]


def ndcg_contribution(rank_zero_based: int) -> float:
    return 1.0 / math.log2(rank_zero_based + 2)


def evaluate_at_lambda(
    scores: torch.Tensor,          # [n_users, n_items+1], seen items already -inf
    pop_penalty: torch.Tensor,     # [n_items+1]
    targets: list[int],
    segments: np.ndarray,
    lam: float,
    topk: int,
) -> dict:
    adjusted = scores - lam * pop_penalty.unsqueeze(0)
    topk_idx = adjusted.topk(topk, dim=1).indices  # [n_users, topk]
    n = len(targets)
    hits = np.zeros(n)
    ndcgs = np.zeros(n)
    target_t = torch.tensor(targets, dtype=torch.long)
    hit_mask = topk_idx == target_t.view(-1, 1)
    hit_rows = hit_mask.any(dim=1)
    match_pos = hit_mask.float().argmax(dim=1)
    for i in range(n):
        if hit_rows[i]:
            hits[i] = 1.0
            ndcgs[i] = ndcg_contribution(int(match_pos[i].item()))
    out = {"hit_rate@10": float(hits.mean()), "ndcg@10": float(ndcgs.mean())}
    for seg in ("head", "tail"):
        mask = segments == seg
        if mask.any():
            out[f"{seg}_hit_rate@10"] = float(hits[mask].mean())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep popularity-debiased reranking on trained checkpoints.")
    parser.add_argument("--dataset-root", default=str(ROOT / "kuairec" / "data"))
    parser.add_argument("--maxlen", type=int, default=150)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--head-percent", type=float, default=0.2)
    parser.add_argument(
        "--checkpoint-root",
        default=str(ROOT / "LLM-rec" / "outputs" / "checkpoints_v1_uniform_negatives"),
        help="Where the (good, uniform-negative) v1 checkpoints live.",
    )
    parser.add_argument(
        "--lambdas", type=float, nargs="+",
        default=[0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0],
    )
    parser.add_argument("--out", default=str(ROOT / "LLM-rec" / "outputs" / "metrics" / "popularity_debias_sweep.json"))
    args = parser.parse_args()

    os.environ["KUAIREC_MATRIX"] = "big"
    from kuairec.test.dataset import prepare_eval_data
    from kuairec.train.dataset import KuaiRecEvalDataset
    from kuairec.train.model import KuaiRecModel
    from kuairec.train.model_llm import LLMKuaiRecModel

    # kuairec.test.main auto-restores trim/head-downsample settings from each
    # checkpoint's metadata.json and reapplies them at eval time (so eval mirrors
    # the exact preprocessing used during training). Do the same here — skipping
    # this silently evaluates a different (non-downsampled) dataset and produces
    # numbers that aren't comparable to the official per-model eval runs.
    sample_meta_path = next(Path(args.checkpoint_root).glob("*/global_step*/metadata.json"))
    with open(sample_meta_path) as f:
        saved_args = json.load(f).get("args", {})
    print(f"Restoring preprocessing from {sample_meta_path}: "
          f"trim={saved_args.get('trim_sequences_to')} "
          f"head_downsample={saved_args.get('head_downsample_percent')}/{saved_args.get('head_downsample_keep_prob')}")

    data, dataset_stats, _ = prepare_eval_data(
        Path(args.dataset_root), maxlen=args.maxlen,
        trim_sequences_to=saved_args.get("trim_sequences_to"),
        head_downsample_percent=saved_args.get("head_downsample_percent"),
        head_downsample_keep_prob=saved_args.get("head_downsample_keep_prob"),
        head_downsample_seed=saved_args.get("head_downsample_seed"),
    )
    eval_dataset = KuaiRecEvalDataset(data, maxlen=args.maxlen)
    num_items = data.num_items
    device = torch.device("cpu")
    n_users = len(eval_dataset)
    print(f"users={n_users}  items={num_items - 1}  maxlen={args.maxlen}")

    # Head/tail segmentation + popularity penalty, identical rule to analyze_transformer_results.py.
    pop = Counter()
    for sample in eval_dataset.samples:
        pop.update(int(i) for i in sample["seq"] if i != 0)
    ranked_items = [item for item, _ in pop.most_common()]
    n_head = max(1, int(math.ceil(len(ranked_items) * args.head_percent)))
    head_items = set(ranked_items[:n_head])
    segments = np.array(["head" if int(s["target"]) in head_items else "tail" for s in eval_dataset.samples])
    print(f"head={n_head} items; targets: {int((segments=='head').sum())} head / {int((segments=='tail').sum())} tail")

    pop_counts = torch.zeros(num_items + 1)
    for item, c in pop.items():
        pop_counts[item] = c
    pop_penalty = torch.log1p(pop_counts)  # log(1 + count); 0 for never-seen items

    seq = torch.as_tensor(np.stack([s["seq"] for s in eval_dataset.samples]), dtype=torch.long)
    lengths = torch.tensor([s["length"] for s in eval_dataset.samples], dtype=torch.long)
    users = torch.tensor([s["user"] for s in eval_dataset.samples], dtype=torch.long)
    targets = [int(s["target"]) for s in eval_dataset.samples]
    history_items = [s["history_items"] for s in eval_dataset.samples]

    model_specs = {
        "A2_ID_Transformer": dict(dirname="a2_id_transformer", use_llm=False, use_user_llm=False),
        "B2_LLM_Transformer": dict(dirname="b2_llm_transformer", use_llm=True, use_user_llm=True,
                                    user_llm_path=str(ROOT / "kuairec/embeddings/user_llm_embeddings.npy")),
        "B2_Gen_LLM_Transformer": dict(dirname="b2_gen_llm_transformer", use_llm=True, use_user_llm=True,
                                        user_llm_path=str(ROOT / "kuairec/embeddings/user_llm_embeddings_generative.npy")),
    }

    results: dict[str, dict] = {}
    for label, spec in model_specs.items():
        ckpt_dir = Path(args.checkpoint_root) / spec["dirname"]
        ckpt_candidates = sorted(
            (p for p in ckpt_dir.iterdir() if p.is_dir() and "global_step" in p.name),
            key=lambda p: int(p.name.split("global_step")[1].split(".")[0]),
        )
        ckpt_path = ckpt_candidates[-1] / "model.pt"
        print(f"\n=== {label}: {ckpt_path} ===")

        if spec["use_llm"]:
            item_llm = torch.tensor(np.load(ROOT / "kuairec/embeddings/item_llm_embeddings.npy"), dtype=torch.float32)
            user_llm = torch.tensor(np.load(spec["user_llm_path"]), dtype=torch.float32) if spec["use_user_llm"] else None
            model = LLMKuaiRecModel(
                num_items=num_items, hidden_units=32, maxlen=args.maxlen, num_heads=1, num_blocks=1,
                dropout_rate=0.2, item_llm_embeddings=item_llm, user_llm_embeddings=user_llm,
                num_users=data.num_users if user_llm is not None else None,
            ).to(device)
        else:
            model = KuaiRecModel(
                num_items=num_items, hidden_units=32, maxlen=args.maxlen, num_heads=1, num_blocks=1, dropout_rate=0.2,
            ).to(device)

        state_dict = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state_dict)
        model.eval()

        eval_batch_size = 128  # match kuairec.test.main's default exactly (batch-size-dependent
                               # float paths in the transformer encoder otherwise shift borderline
                               # top-10 rankings and silently change Hit@10 by a large margin)
        with torch.no_grad():
            if spec["use_llm"] and spec["use_user_llm"]:
                all_item_ids = torch.arange(num_items + 1, dtype=torch.long)
                item_embeddings = F.normalize(model._item_token(all_item_ids), dim=-1)
            else:
                item_embeddings = F.normalize(model.item_embedding.weight, dim=-1)

            user_reprs = []
            for start in range(0, seq.size(0), eval_batch_size):
                end = start + eval_batch_size
                seq_b = seq[start:end]
                len_b = lengths[start:end]
                if spec["use_llm"] and spec["use_user_llm"]:
                    users_b = users[start:end]
                    encoded_b = model.encode_sequence(seq_b, user_ids=users_b)
                    positions_b = len_b - 1 + 1  # +1 for the prepended [USER] prefix token
                else:
                    encoded_b = model.encode_sequence(seq_b)
                    positions_b = len_b - 1
                idx_b = torch.arange(seq_b.size(0))
                user_reprs.append(encoded_b[idx_b, positions_b])
            user_repr = F.normalize(torch.cat(user_reprs, dim=0), dim=-1)
            scores = torch.matmul(user_repr, item_embeddings.T)  # [n_users, n_items+1]
            scores[:, 0] = float("-inf")
            for row, seen in enumerate(history_items):
                if seen:
                    scores[row, torch.tensor(list(seen), dtype=torch.long)] = float("-inf")

        per_lambda = {}
        for lam in args.lambdas:
            per_lambda[str(lam)] = evaluate_at_lambda(scores, pop_penalty, targets, segments, lam, args.topk)
            r = per_lambda[str(lam)]
            print(f"  lambda={lam:4.2f}  hit={r['hit_rate@10']*100:5.2f}%  "
                  f"head={r.get('head_hit_rate@10', float('nan'))*100:5.2f}%  "
                  f"tail={r.get('tail_hit_rate@10', float('nan'))*100:5.2f}%")
        results[label] = per_lambda

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
