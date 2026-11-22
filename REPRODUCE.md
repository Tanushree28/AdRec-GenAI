# Reproducing AdRec-GenAI

This guide covers setup and every experiment in the paper, in order: clone the repo, install it, get the data, build the LLM embeddings, train the six models, evaluate them, and rebuild the paper. Run all commands from the **repository root** unless a step says otherwise.

---

## 0. What's in this repo

The paper compares six models across two tracks on the KuaiRec `big_matrix` dataset (7,176 users × 10,728 videos).

| Track | Models | Task | Where it runs |
|---|---|---|---|
| **MLP (regression)** | A1 (ID only), B1 (ID + LLM text, raw user profile), B1-Gen (ID + LLM text, LLM-written user summary) | Predict `watch_ratio` (MSE) | Locally, CPU is fine |
| **Transformer (ranking)** | A2 (ID only), B2 (+ LLM text, raw profile), B2-Gen (+ LLM text, LLM-written summary) | Predict the next video (Hit@10, NDCG@10) | GPU recommended (Google Colab) |

"LLM text" means 384-dim sentence-transformer embeddings (`paraphrase-multilingual-MiniLM-L12-v2`) built from video captions and categories. The "-Gen" variants first have Mistral-7B rewrite each user's history as a 2-sentence summary, then embed that summary.

### Folder map

```
AdRec-GenAI/
├── requirements.txt
├── kuairec/                       # Transformer track (A2 / B2 / B2-Gen)
│   ├── data/                      # ← put the KuaiRec CSVs here (gitignored, you must download)
│   ├── embeddings/                # pre-built LLM embeddings (committed to git)
│   ├── train/                     # dataset.py, model.py, model_llm.py, main.py (training)
│   └── test/                      # main.py (evaluation: Hit@10 / NDCG@10)
├── LLM-rec/                       # MLP track + all analysis scripts
│   ├── config/base.yaml           # data paths + hyperparameters  ← EDIT THIS
│   ├── config/generation_config.yaml  # embedding / summary generation settings
│   ├── src/run_all.py             # trains A1, B1, B1-Gen (and launches transformers)
│   ├── src/build_*_embeddings.py  # rebuild LLM embeddings
│   ├── src/analyze_transformer_results.py, eval_baselines.py, ...  # paper analysis
│   └── outputs/                   # checkpoints, metrics JSON, eval results, plots
├── colab_generate_summaries.ipynb # Colab: Mistral-7B user summaries (A100)
├── colab_train_transformers.ipynb # Colab: train A2 / B2 / B2-Gen (GPU)
├── Generative_AI_for_Short_Video_.../main.tex   # the paper (IEEEtran)
├── train/, test/, tools/          # older Tencent-dataset baseline (not used by the paper)
└── PAPER_CHANGES.md, review.txt   # reviewer feedback and the revision plan
```

---

## 1. Requirements

- **Python 3.10 or newer.** Developed on Python 3.14 with torch 2.9.1.
- **RAM:** 16 GB. `big_matrix.csv` is 1 GB and loads fully into memory.
- **Disk:** about 3 GB for the data, plus about 2.5 GB for each full set of transformer checkpoints.
- **GPU:** optional for the MLPs, strongly recommended for the transformers. The Colab notebooks expect an L4 or A100.
- **Optional tools:** [`tectonic`](https://tectonic-typesetting.github.io/) to compile the paper (`brew install tectonic`). [`ollama`](https://ollama.com/) only if you generate user summaries locally instead of on Colab.

---

## 2. Clone and install

```bash
git clone https://github.com/Tanushree28/AdRec-GenAI.git
cd AdRec-GenAI

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

> ⚠️ **If that fails with `No matching distribution found for pyyaml-safe-loader`:** that package isn't on PyPI and nothing in the code imports it. Skip it:
> ```bash
> grep -v pyyaml-safe-loader requirements.txt > /tmp/requirements.clean.txt
> pip install -r /tmp/requirements.clean.txt
> ```

Check the install:

```bash
python -c "import torch, pandas, sentence_transformers; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"
```

---

## 3. Download the KuaiRec dataset

The data is **not** in git: `data/` folders are gitignored.

1. Download **KuaiRec 2.0** from <https://kuairec.com/> (download links are also in the [KuaiRec GitHub repo](https://github.com/chongminggao/KuaiRec)).
2. Unzip it and copy the CSVs into `kuairec/data/`:

```bash
mkdir -p kuairec/data
cp /path/to/KuaiRec/data/*.csv kuairec/data/
ls -lh kuairec/data/
```

You should see:

| File | Size | Needed for |
|---|---|---|
| `big_matrix.csv` | ~1.0 GB | **Everything** (all six models) |
| `kuairec_caption_category.csv` | ~25 MB | Building LLM item and user embeddings |
| `small_matrix.csv` | ~390 MB | Not used by the paper (older small-matrix runs) |
| `item_categories.csv`, `user_features.csv`, `item_daily_features.csv`, `social_network.csv` | small | Optional side info / diagnostics |

---

## 4. Point the config at your copy of the repo

`LLM-rec/config/base.yaml` contains **absolute paths from the original author's machine**. Change them to your own:

```yaml
data:
  big_matrix_path: "/ABSOLUTE/PATH/TO/AdRec-GenAI/kuairec/data/big_matrix.csv"
  small_matrix_path: "/ABSOLUTE/PATH/TO/AdRec-GenAI/kuairec/data/small_matrix.csv"
```

Or patch both lines with a single command (macOS/Linux):

```bash
python - <<'EOF'
import pathlib, re
p = pathlib.Path("LLM-rec/config/base.yaml")
root = pathlib.Path.cwd()
s = re.sub(r'(big_matrix_path:\s*)"[^"]*"', rf'\1"{root}/kuairec/data/big_matrix.csv"', p.read_text())
s = re.sub(r'(small_matrix_path:\s*)"[^"]*"', rf'\1"{root}/kuairec/data/small_matrix.csv"', s)
p.write_text(s); print(s[:400])
EOF
```

Other settings in the same file: `batch_size` (MLP, 512), `transformer_batch_size`, `num_epochs` (40), `patience` (5), `learning_rate` (1e-3), `val_ratio` (0.1), and the embedding sizes.

### (Optional) Hugging Face token

You only need this to generate user summaries through the Hugging Face API (step 5c, backend `huggingface`). Create a `.env` file in the repo root; it's gitignored, so never commit it:

```bash
echo "HF_TOKEN=hf_your_token_here" > .env
```

---

## 5. LLM embeddings (already built; you can skip this step)

The pre-built embeddings are committed in `kuairec/embeddings/`:

| File | What it is | Built by |
|---|---|---|
| `item_llm_embeddings.npy` | one 384-d vector per video (row = raw `video_id`) | step 5a |
| `user_llm_embeddings.npy` | one vector per user from the **raw** top-20 history text (row = raw `user_id`) | step 5b |
| `user_generative_summaries.json` | Mistral-7B 2-sentence summary for every user | step 5c (Colab) |
| `user_llm_embeddings_generative.npy` | the summaries above, embedded | step 5d |
| `*_metadata*.json` | model name, settings, MD5 and examples for each file (reproducibility record) | written automatically |

Every setting lives in `LLM-rec/config/generation_config.yaml`. Follow the steps below only if you want to rebuild the files from scratch. The sentence-transformer model downloads automatically the first time.

**5a. Item embeddings** (a few minutes):
```bash
python LLM-rec/src/build_item_llm_embeddings.py
```

**5b. Raw user-profile embeddings** (about 1 minute):
```bash
python LLM-rec/src/build_user_llm_embeddings.py
```

**5c. Generative user summaries.** Choose one option:
- **Option A (what the paper used): Colab + Mistral-7B.** Upload `big_matrix.csv` and `kuairec_caption_category.csv` to Google Drive and open `colab_generate_summaries.ipynb` on an **A100**. Set the Drive paths in Cell 2, then run every cell. Download the resulting `user_generative_summaries.json` into `kuairec/embeddings/`. This takes several hours for all 7,176 users and the run can be resumed if interrupted.
- **Option B: run locally with Ollama.** This uses `llama3.1:8b`, a *different* model from the paper:
  ```bash
  ollama serve &                 # in another terminal
  ollama pull llama3.1:8b
  python LLM-rec/src/build_generative_user_profiles.py
  ```

**5d. Embed the summaries:**
```bash
python LLM-rec/src/build_user_llm_embeddings.py --use_generative
```

---

## 6. Train the MLP track (A1, B1, B1-Gen), locally

```bash
python LLM-rec/src/run_all.py --models a1        # A1  Baseline MLP (ID only)
python LLM-rec/src/run_all.py --models b1        # B1  + item LLM + raw user LLM
python LLM-rec/src/run_all.py --models b1_gen    # B1-Gen  + item LLM + generative user LLM
```

- Each epoch takes about 2 minutes on an M-series Mac. Early stopping (patience 5) usually stops a run within 15 epochs.
- The device is picked automatically: CUDA, then MPS, then CPU. If MPS crashes with `Failed to allocate IOGPUDeviceShmem`, force CPU by adding `device: cpu` under `training:` in `base.yaml`.
- Outputs:
  - `LLM-rec/outputs/metrics/{a1_baseline_mlp,b1_llm_mlp,b1_gen_llm_mlp}.json`: per-epoch train/val MSE and the best epoch
  - `LLM-rec/outputs/checkpoints/{...}.pt`: weights from the best epoch

> Don't use `python -m LLM-rec.src.run_all` (the hyphen breaks `-m`). Always call it by file path as shown.

---

## 7. Train the transformer track (A2, B2, B2-Gen)

### Option A — Google Colab (what the paper used)

1. Push your code to GitHub; the notebook clones `Tanushree28/AdRec-GenAI`.
2. Upload `big_matrix.csv`, `user_features.csv` and `item_categories.csv` to `MyDrive/AdRec-GenAI-data/`. Also upload both `user_llm_embeddings*.npy` files.
3. Open `colab_train_transformers.ipynb`, choose a **GPU** runtime (L4 or A100), and run every cell.
4. Download `transformer_outputs.zip` and unzip it into the repo:
   ```bash
   unzip transformer_outputs.zip -d LLM-rec/outputs/
   ```

### Option B — run locally or on any GPU machine

`run_all.py` sets the environment variables and calls `kuairec.train.main`:

```bash
python LLM-rec/src/run_all.py --models a2        # A2  ID-Transformer
python LLM-rec/src/run_all.py --models b2        # B2  LLM-Transformer (raw user emb)
python LLM-rec/src/run_all.py --models b2_gen    # B2-Gen  LLM-Transformer (generative user emb)
```

> ⚠️ **Negative sampling:** the code now defaults to `--neg_sampling_power 0.75` (popularity-weighted). The paper's **main** results used uniform negatives (`0`). `run_all.py` has no option for this, so to reproduce the main results call the trainer directly:
> ```bash
> export KUAIREC_MATRIX=big
> export TRAIN_CKPT_PATH=LLM-rec/outputs/checkpoints/a2_id_transformer
> export TRAIN_TF_EVENTS_PATH=LLM-rec/outputs/events/a2_id_transformer
> export TRAIN_LOG_PATH=LLM-rec/outputs/logs/a2_id_transformer
> python -m kuairec.train.main --num_epochs 40 --batch_size 32 --device cuda --neg_sampling_power 0
> # B2:     add  --use_llm_emb --use_user_llm                      (and change the 3 paths above to b2_llm_transformer)
> # B2-Gen: add  --use_llm_emb --use_user_llm --user_llm_path kuairec/embeddings/user_llm_embeddings_generative.npy
> ```
> Use `--device cpu` (or `mps`) if you have no CUDA GPU. That's much slower.

Settings the paper used: `maxlen 150`, `hidden_units 32`, 1 block, 1 head, dropout 0.2, lr 1e-3, batch 32, 40 epochs, sequences trimmed to the last 150 items, and the top 1% of items downsampled with keep probability 0.3. One checkpoint is saved per epoch:

```
LLM-rec/outputs/checkpoints/<model>/global_step<N>.valid_loss=<X>/{model.pt, metadata.json}
```

`metadata.json` records every training argument; evaluation reads it back automatically.

> The checkpoints behind the paper's main (uniform-negative) results are stored in `LLM-rec/outputs/checkpoints_v1_uniform_negatives/`. `LLM-rec/outputs/checkpoints/` holds the later popularity-weighted run.

---

## 8. Evaluate the transformers (Hit@10 / NDCG@10)

Use the final checkpoint (epoch 40 = `global_step8080`) of each model. Example with the paper's v1 checkpoints:

```bash
export KUAIREC_MATRIX=big
CK=LLM-rec/outputs/checkpoints_v1_uniform_negatives

python -m kuairec.test.main --dataset-root kuairec/data \
  --checkpoint $CK/a2_id_transformer/global_step8080.valid_loss=0.9053/model.pt \
  --result-dir LLM-rec/outputs/eval_results/a2_id_transformer

python -m kuairec.test.main --dataset-root kuairec/data --use-llm-emb --use-user-llm \
  --checkpoint $CK/b2_llm_transformer/global_step8080.valid_loss=1.0334/model.pt \
  --result-dir LLM-rec/outputs/eval_results/b2_llm_transformer

python -m kuairec.test.main --dataset-root kuairec/data --use-llm-emb --use-user-llm \
  --user-llm-path kuairec/embeddings/user_llm_embeddings_generative.npy \
  --checkpoint $CK/b2_gen_llm_transformer/global_step8080.valid_loss=0.9749/model.pt \
  --result-dir LLM-rec/outputs/eval_results/b2_gen_llm_transformer
```

Each run writes `metrics.json`, `summary.txt`, `recommendation_diagnostics.json` and `recommendations.jsonl` (per-user top-10, target and hit) into its `--result-dir`. CPU is fine for this step: it takes a few minutes per model.

> Always set `KUAIREC_MATRIX=big`. Without it, the loader falls back to `small_matrix.csv`.
> Don't trust the "Evaluation snapshot" printed at the end of a training log. It reads a stale `kuairec/eval_results/metrics.json`. Use the numbers from this step.

---

## 9. Analysis scripts (tables and figures in the paper)

Run them in this order once steps 6–8 are done:

```bash
# Popularity / random baselines, with head-vs-tail split and bootstrap CIs
python LLM-rec/src/eval_baselines.py --maxlen 150
#   -> LLM-rec/outputs/metrics/heuristic_baselines.json

# Head/tail + paired bootstrap significance for A2 / B2 / B2-Gen vs. baselines
python LLM-rec/src/analyze_transformer_results.py --eval-dir LLM-rec/outputs/eval_results
#   -> LLM-rec/outputs/metrics/transformer_analysis.json

# Post-hoc popularity debiasing sweep (reuses the v1 checkpoints, no retraining)
python LLM-rec/src/rerank_popularity_debias.py
#   -> LLM-rec/outputs/metrics/popularity_debias_sweep.json

# Regenerate the paper figures from the metrics JSON files
python LLM-rec/src/generate_paper_figures_v2.py
#   -> Generative_AI_for_Short_Video_.../img/*.png
```

> Use `generate_paper_figures_v2.py`. The old `generate_paper_figures.py` hard-coded stale numbers and has been removed.

---

## 10. Build the paper PDF

```bash
cd Generative_AI_for_Short_Video_Feed_Recommendation_on_KuaiRec__A_Proxy_Study_for_In_Feed_Ad_Optimization
tectonic main.tex          # writes main.pdf (pdflatex also works if you have TeX Live)
```

---

## 11. Important files to read first

| File | Why it matters |
|---|---|
| `LLM-rec/config/base.yaml` | Data paths and every MLP/transformer hyperparameter |
| `LLM-rec/config/generation_config.yaml` | How item and user text is built and embedded, plus the summary prompt |
| `LLM-rec/src/run_all.py` | Entry point for all six models; holds the MLP train/val loop |
| `LLM-rec/src/data_loader.py` | MLP data loading and the 90/10 train/val split |
| `LLM-rec/src/models/baseline_mlp.py`, `llm_mlp.py` | A1 and B1/B1-Gen architectures |
| `kuairec/train/dataset.py` | Transformer data: id reindexing, sequence trimming, head downsampling, negative sampling, leave-one-out eval set |
| `kuairec/train/model.py`, `model_llm.py` | Transformer architectures and the InfoNCE loss |
| `kuairec/train/main.py` | Transformer training loop and CLI flags |
| `kuairec/test/main.py`, `kuairec/test/dataset.py` | Ranking evaluation (Hit@10 / NDCG@10) |
| `LLM-rec/src/build_user_llm_embeddings.py` | How user profiles are built (top-20 videos by `watch_ratio`) |
| `PAPER_CHANGES.md`, `review.txt` | What reviewers asked for and how the paper was revised |

---

## 12. Known issues (audit of 2026-11-22, not yet fixed)

An end-to-end audit found the problems below. **The numbers currently in the paper were produced by code that has these issues**, so fix them before trusting or citing any result.

**Transformer track**
1. **Evaluation reads the wrong position.** `kuairec/test/main.py` takes the user vector at `encoded[:, lengths - 1]`, but sequences are right-aligned (padding on the left), so the last item sits at index `maxlen - 1`. Re-scoring the v1 checkpoints at the correct position raises A2 from 1.11% to about 5.95% Hit@10.
2. **No causal attention mask.** `model.py` and `model_llm.py` call `self.encoder(x, src_key_padding_mask=...)` without `mask=`, so during training each position can see the item it's supposed to predict. Fixing this needs retraining.
3. **LLM embeddings land on the wrong ids in B2/B2-Gen.** `load_kuairec_data` sorts ids as strings ("0", "1", "10", "100", …), but `LLMKuaiRecModel._align_to_reindexed_ids` assumes reid = raw id + 1. Only about 0.1% of items and users get their own embedding. The MLP track isn't affected.
4. **The popularity baseline uses a different test set.** `analyze_transformer_results.py` builds its eval data without head downsampling, but the transformers were evaluated with it, so about 10% of users have a different target. On the transformers' actual test set, popularity scores 1.16%, not 5.87%.
5. The held-out test item is also the final training target for users in the training split. The measured effect is negligible, but it's a protocol flaw.

**MLP track**
1. `make_dataloaders` uses an **unseeded** `random_split`, so A1, B1 and B1-Gen were each scored on a different validation set. Even a constant predictor's MSE varies between 2.59 and 3.04 across splits.
2. The paper says `watch_ratio` is clipped to [0, 5] and the split uses seed 42. The code does neither.
3. User profiles (raw and Mistral) are built from each user's top-20 videos by `watch_ratio` over the **whole** matrix, which includes the validation rows being scored. Those rows are 1.15% of validation rows but carry 75.7% of a constant predictor's squared error.

---

## 13. Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'kuairec'` | Run from the repo root with `python -m kuairec...`. If you run a script by path, prefix it with `PYTHONPATH=.` |
| Training or eval silently uses `small_matrix` | `export KUAIREC_MATRIX=big` |
| CUDA out of memory (transformers) | Lower `--batch_size` (32 fits a 22–24 GB card on big_matrix) |
| MPS `Failed to allocate IOGPUDeviceShmem` | Use CPU (`device: cpu` in `base.yaml`, or `--device cpu`) |
| `FileNotFoundError: .../big_matrix.csv` (MLPs) | Fix the absolute paths in `LLM-rec/config/base.yaml` (step 4) |
| `pip` fails on `pyyaml-safe-loader` | See the note in step 2 |
