# Paper Revision Guide — `final_submitted.pdf` → Resubmission

**What this file is:** a section-by-section list of what to change in the LaTeX source on Overleaf,
based on all experiments run since the RecSys 2026 submission.

**Source of truth for every number below:**

- `LLM-rec/outputs/metrics/a1_baseline_mlp.json`, `b1_llm_mlp.json`, `b1_gen_llm_mlp.json` (MLP track)
- `LLM-rec/outputs/metrics/transformer_analysis.json` (Transformer track, main results)
- `LLM-rec/outputs/metrics/transformer_analysis_v2_popweighted.json` (popularity-weighted negatives ablation)
- `LLM-rec/outputs/metrics/popularity_debias_sweep.json` (post-hoc debiasing ablation)
- `LLM-rec/outputs/metrics/heuristic_baselines.json` (random / popularity baselines)

---

## ⚠️ READ THIS FIRST — two things that change the paper's story

### 1. The "+220% Hit@10" headline claim is dead

That number came from the 5-epoch, small_matrix run. On the converged 40-epoch big_matrix run the
gap collapses from **+220% to +17.5%**, and a paired bootstrap test says the A2→B2-Gen difference is
**not statistically significant** (p ≈ 0.30).

You cannot keep this claim. Every place it appears (Abstract, §6.3, §6.4, §7 Discussion, §8
Conclusion) must be rewritten. This is unavoidable — Reviewer 1 and Reviewer 3 explicitly asked for
convergence and significance testing, and running both is what killed the number.

**The good news:** the MLP track got _much_ stronger and now tells a cleaner story (see §2 below).
The new honest headline is the **B1 → B1-Gen** result, which is significant and monotonic.

### 2. Popularity-weighted negative sampling did NOT fix popularity collapse

Reviewer 2 attacked the paper for claiming bias mitigation that its own diversity numbers disproved.
The fix was attempted (commit `bd71da6`, popularity-weighted negatives) and **it made things worse** —
overall Hit@10 dropped roughly 3×, and it inverted the model ordering.

Recommendation: **report it as an honest negative result** rather than hiding it. It directly answers
Reviewer 2's criticism and demonstrates rigor. Details in the new §6.7 below.

---

## Change 1 — Title, Abstract, Keywords (Reviewers 1, 2, 3 all flagged this)

All three reviewers called the "in-feed ad optimization" framing misleading. Drop it entirely.

**Title — remove the ad framing:**

```latex
% OLD
\title{Generative AI for Short-Video Feed Recommendation on KuaiRec:
       A Proxy Study for In-Feed Ad Optimization}

% NEW
\title{Generative Semantic Enhancement for Short-Video Feed Recommendation:
       A Converged Study on KuaiRec}
```

**Keywords — remove `In-feed Advertising`:**

```latex
% OLD
Short-video Recommendation; Large Language Models; Generative Semantic Enhancement; In-feed Advertising

% NEW
x
```

**Abstract — full replacement.** The old one leads with "+220%" and "advertisements are seamlessly
interleaved". Replace with:

> Short-video platforms such as TikTok, Instagram Reels, and Kuaishou have become dominant channels
> for digital content consumption. Existing frameworks built on the KuaiRec dataset rely
> predominantly on ID-based and hand-crafted features, limiting their ability to capture
> content-level semantic relationships — particularly for long-tail items with sparse interaction
> histories. We propose the Generative Semantic Enhancement (GSE) framework, which integrates large
> language model (LLM) representations into standard recommendation pipelines. GSE constructs
> semantic embeddings for both items and users from video metadata and interaction histories,
> combining them with traditional ID features. User profiles are enriched through Mistral-7B-generated
> two-sentence summaries, replacing raw item-concatenation approaches that overflow the 128-token
> encoder limit. We evaluate six variants across two architectures on the full KuaiRec big_matrix
> (7,176 users × 10,727 items), training all models to convergence (40 epochs with early stopping)
> and reporting paired bootstrap significance tests against random and popularity heuristics. On the
> regression track, generative summarization reduces watch-ratio MSE by 10.4% relative to the ID-only
> baseline, with the generative variant outperforming raw concatenation by a further 1.8%. On the
> sequential ranking track, generative profiles improve Hit@10 by 13.3% over raw concatenation
> (p < 0.01), though the overall gain over the ID-only Transformer is not statistically significant.
> We further report a negative result: neither popularity-weighted negative sampling nor post-hoc
> score debiasing improves long-tail coverage, and all neural variants remain below a trivial
> popularity heuristic. We argue this reflects a structural property of KuaiRec's dense observation
> matrix rather than a defect of semantic enhancement, and release full analysis code.

> **Note:** the abstract now states the negative results up front. Reviewers punish papers that bury
> them, and Reviewer 2 already praised the original for being "forthright with limitations."

**Also remove the ad framing from:**

- §1 Introduction — the paragraph beginning "Although real-world advertising logs appear to be a
  natural data source…" Keep the KuaiRec justification, delete the "proxy environment for
  investigating feed-based advertising optimization" conclusion.
- §1 — "these methods do not explicitly incorporate signals unique to advertising scenarios"
- §5.1 — "and treat it as a proxy environment for in-feed ad optimization"
- §8 Conclusion — "using KuaiRec as a proxy environment for news feed advertising optimization"
- ACM Reference Format block (title string)

---

## Change 2 — §6.1 Experimental Setup

Two substantive changes: the dataset and the training length.

```latex
% OLD
We conduct experiments on the KuaiRec dataset[1], specifically the small_matrix
(1,411 users × 3,327 items, nearly fully observed), for training and evaluation.
...
All models are trained for 5 epochs using the Adam optimizer (lr = 0.001), with a
batch size of 512 for MLPs and 64 for Transformers.

% NEW
We conduct experiments on the KuaiRec dataset [1], using the full big_matrix
(7,176 users × 10,727 items, 926,229 interactions after preprocessing) for training
and evaluation. This is a 5.1x increase in users and a 3.2x increase in catalogue size
over the small_matrix used in our earlier work, and addresses the concern that
small-scale evaluation cannot support conclusions about real-world behaviour.
...
All models are trained to convergence for up to 40 epochs using the Adam optimizer
(lr = 0.001) with early stopping on validation loss, with a batch size of 512 for
MLPs and 32 for Transformers. Sequences are trimmed to the most recent 150
interactions per user (mean length 129.1). To limit head-item domination we
downsample the top 1% most frequent items with keep probability 0.3.
```

**Add a new paragraph on negative sampling** — Reviewer 3 explicitly asked for this
("Please clarify the negative sampling strategy used in InfoNCE training"):

> **CORRECTION (verified against the code on 2026-08-17):** an earlier draft of this
> section described the loss as a full-catalogue softmax over all 10,727 items. **That is
> wrong.** `kuairec/train/model.py:99-106` builds the denominator from *in-batch pooled
> negatives*, not the full catalogue. Use the version below — it matches the
> implementation. Getting this wrong would be especially damaging since Reviewer 3 asked
> about negative sampling specifically.

Accurate description (this is what is now in `main.tex`):

```latex
\subsection{Negative Sampling}
For each position in a training sequence we draw one negative item by rejection
sampling from a dampened popularity distribution $p_i \propto f_i^{\alpha}$, where
$f_i$ is the corpus frequency of item $i$ and $\alpha$ is a tunable exponent.
Candidates already present in the user's history and the padding token are rejected.
Our main configuration uses $\alpha = 0$, which reduces to uniform sampling over the
unseen catalogue; Section~\ref{sec:debias} evaluates $\alpha = 0.75$, the word2vec
convention.

Within the loss, all negatives sampled across a batch are pooled and shared: every
positive position is contrasted against the entire pooled set rather than against its
own negative alone. With batch size 32 and maximum sequence length 150, the
denominator therefore contains up to 4{,}800 negative candidates per positive.
```

Mechanism, for reference:
- `kuairec/train/dataset.py:426-443` — one negative per position, rejection-sampled from `freq^alpha`, excluding the user's history and PAD.
- `kuairec/train/model.py:100-104` — `neg_all = neg_embs.reshape(-1, hidden)` flattens **all** batch negatives into one shared pool; every positive scores against all of them.
- Reproducibility note: the code default for `--neg_sampling_power` is now **0.75** (changed by commit `bd71da6`). The main results in the paper were produced with **α = 0**. Anyone reproducing must pass `--neg_sampling_power 0` explicitly.

---

## Change 3 — Table 2 (MLP Regression Results) — REPLACE ALL NUMBERS

The story inverted. In the submitted paper B1 (raw) was **worse** than A1, and only B1-Gen beat the
baseline. After convergence on big_matrix, **both** LLM variants beat A1 and the ordering is cleanly
monotonic A1 > B1 > B1-Gen. This is now the paper's strongest result.

| Metric                  | A1 Baseline | B1 LLM-MLP (raw)     | B1-Gen LLM-MLP (gen.) | B1-Gen vs A1 |
| ----------------------- | ----------- | -------------------- | --------------------- | ------------ |
| Val MSE                 | 2.8920      | 2.6377               | **2.5908**            | **−10.4%**   |
| Val RMSE                | 1.7006      | 1.6241               | **1.6096**            | **−5.4%**    |
| Best Epoch              | 6           | 8                    | 4                     | —            |
| Epochs Run (early stop) | 11          | 13                   | 9                     | —            |
| vs A1 (MSE)             | —           | −8.8%                | −10.4%                | —            |
| User Profile            | ID only     | Raw concat (583 tok) | Mistral-7B (~60 tok)  | —            |

LaTeX:

```latex
\begin{tabular}{lcccc}
\toprule
Metric & A1 Baseline & B1 LLM-MLP (raw) & B1-Gen LLM-MLP (gen.) & vs A1 \\
\midrule
Val MSE      & 2.8920 & 2.6377 & \textbf{2.5908} & \textbf{-10.4\%} \\
Val RMSE     & 1.7006 & 1.6241 & \textbf{1.6096} & \textbf{-5.4\%} \\
Best Epoch   & 6 & 8 & 4 & --- \\
Epochs Run   & 11 & 13 & 9 & --- \\
vs A1 (MSE)  & --- & -8.8\% & -10.4\% & --- \\
User Profile & ID only & Raw concat (583 tok) & Mistral-7B ($\sim$60 tok) & --- \\
\bottomrule
\end{tabular}
```

**Rewrite the §6.2 body text.** The old text says B1 "underperforms A1 due to token truncation" and
attributes it to overfitting. **That is no longer true and must be deleted.** Replace with:

> Both LLM-enhanced variants outperform the ID-only baseline, and the ordering is monotonic:
> A1 (2.8920) > B1 (2.6377) > B1-Gen (2.5908). Raw semantic concatenation alone yields an 8.8%
> MSE reduction, and generative summarization contributes a further 1.8% on top of it, for a total
> 10.4% reduction over the baseline. Notably, this monotonic ordering does not appear under short
> training: in a 5-epoch regime the raw variant B1 underperforms A1, and only the generative variant
> recovers. Convergence is therefore a prerequisite for observing the benefit of semantic features,
> and short-schedule comparisons can invert the apparent ranking of representation strategies. We
> regard this as a methodological finding in its own right.

> **Note:** this turns Reviewer 1's "only trained 5 epochs" criticism into a contribution — you now
> have evidence that the 5-epoch conclusion was actively misleading, not merely incomplete.

---

## Change 4 — Table 3 (Transformer Ranking) — REPLACE ALL NUMBERS

Old table reported Hit@10 of 0.0025 / 0.0080 / 0.0080 (B2 and B2-Gen identical — the thing Reviewer 2
attacked). After convergence they separate properly, but absolute values and gaps both change.

New Table 3 (40 epochs, big_matrix, full-catalogue ranking over 10,727 items, 7,176 users):

| Metric           | A2 ID-Transformer | B2 LLM-Trans. (raw) | B2-Gen LLM-Trans. (gen.) |
| ---------------- | ----------------- | ------------------- | ------------------------ |
| Hit@10           | 0.01115           | 0.01157             | **0.01310**              |
| NDCG@10          | 0.00484           | 0.00569             | **0.00632**              |
| Hit@10 95% CI    | [0.0086, 0.0135]  | [0.0092, 0.0141]    | [0.0106, 0.0159]         |
| Best Val InfoNCE | 1.4102            | 1.4793              | 1.5266                   |
| Best Epoch       | 40                | 38                  | 38                       |
| vs A2 (Hit@10)   | —                 | +3.8%               | +17.5%                   |
| User signal      | None              | LLM prefix (raw)    | LLM prefix (Mistral-7B)  |
| Item signal      | ID only           | ID + frozen LLM     | ID + frozen LLM          |

```latex
\begin{tabular}{lccc}
\toprule
Metric & A2 ID-Trans. & B2 LLM-Trans. (raw) & B2-Gen LLM-Trans. (gen.) \\
\midrule
Hit@10           & 0.01115 & 0.01157 & \textbf{0.01310} \\
NDCG@10          & 0.00484 & 0.00569 & \textbf{0.00632} \\
Hit@10 95\% CI   & [.0086,.0135] & [.0092,.0141] & [.0106,.0159] \\
Best Val InfoNCE & 1.4102 & 1.4793 & 1.5266 \\
Best Epoch       & 40 & 38 & 38 \\
vs A2 (Hit@10)   & --- & +3.8\% & +17.5\% \\
\bottomrule
\end{tabular}
```

**Rewrite §6.3 entirely.** Delete every occurrence of "220%", "0.0080 vs 0.0025", and "B2-Gen achieves
the same metrics as B2-raw". Replace the body with:

> Under convergence, the three sequential variants separate monotonically:
> A2 (0.01115) < B2 (0.01157) < B2-Gen (0.01310) on Hit@10, with the same ordering on NDCG@10
> (0.00484 < 0.00569 < 0.00632). Generative user summaries improve Hit@10 by 13.3% over raw
> concatenation and 17.5% over the ID-only Transformer.
>
> Section 6.6 shows that only the B2 → B2-Gen contrast is statistically significant; the A2 → B2
> contrast is not. We therefore claim evidence for the value of _generative_ profile compression over
> raw concatenation, but we do not claim that semantic augmentation alone significantly improves
> sequential ranking at this scale. This is a weaker claim than in our earlier short-schedule
> experiments, where an apparent 220% gain over the ID baseline proved to be an artefact of
> non-convergence.

> **Note:** explicitly retracting your own earlier number is the right call here. Reviewers who saw
> the first submission will check, and owning it costs far less than being caught.

---

## Change 5 — Table 4 (Full Ablation) — REPLACE

| Variant | Track       | Best Val Loss | Hit@10      | NDCG@10     | User Profile Type                   |
| ------- | ----------- | ------------- | ----------- | ----------- | ----------------------------------- |
| A1      | MLP (MSE)   | 2.8920        | —           | —           | ID only                             |
| B1      | MLP (MSE)   | 2.6377        | —           | —           | Raw concat (583 tok, 78% truncated) |
| B1-Gen  | MLP (MSE)   | **2.5908**    | —           | —           | Mistral-7B summary (~60 tok, full)  |
| A2      | Transformer | 1.4102        | 0.01115     | 0.00484     | ID only                             |
| B2      | Transformer | 1.4793        | 0.01157     | 0.00569     | Raw concat LLM prefix               |
| B2-Gen  | Transformer | 1.5266        | **0.01310** | **0.00632** | Mistral-7B LLM prefix               |

> **Important caveat to add as a table footnote:** validation InfoNCE loss and held-out Hit@10 are
> _anti-correlated_ across the Transformer variants (A2 has the lowest loss but the worst Hit@10).
> Validation loss is computed against in-sequence targets while Hit@10 ranks against the full
> catalogue. Do not present validation loss as evidence of ranking quality — a reviewer will notice
> the inversion. Suggested footnote:
>
> _"Validation InfoNCE is computed over in-batch sequence positions and is not monotonically related
> to full-catalogue Hit@10; we report both for completeness but base all claims on the ranking metrics."_

---

## Change 6 — NEW SECTION §6.5: Comparison Against Heuristic Baselines

Reviewers 1 and 3 both demanded this ("include some simple heuristic based baselines", "include
comparisons with strong published baselines"). Insert **before** the diversity section.

```latex
\subsection{Comparison Against Heuristic Baselines}
```

Table 5 — Heuristic baselines vs. neural variants (identical protocol: maxlen 150, top-10,
full catalogue of 10,727 items, 7,176 users):

| Model                                 | Hit@10      | NDCG@10     | vs Random |
| ------------------------------------- | ----------- | ----------- | --------- |
| Random                                | 0.00095     | 0.00044     | 1.0×      |
| **Popularity (top-10 most frequent)** | **0.05867** | **0.02943** | **61.7×** |
| A2 ID-Transformer                     | 0.01115     | 0.00484     | 11.7×     |
| B2 LLM-Transformer                    | 0.01157     | 0.00569     | 12.2×     |
| B2-Gen LLM-Transformer                | 0.01310     | 0.00632     | 13.8×     |

Body text:

> All neural variants outperform random ranking by 11.7–13.8× (p < 0.0001, paired bootstrap),
> confirming that meaningful learning occurs. However, a trivial popularity heuristic that recommends
> the ten globally most-frequent items to every user achieves Hit@10 of 0.0587, outperforming the best
> neural variant by 4.5×. We report this directly rather than omitting it.
>
> This gap is a property of the evaluation setting as much as of the models. KuaiRec's big_matrix is
> heavily head-concentrated: the top 1% of items account for 12.2% of interactions and the top 10%
> for 74.0%. Under leave-one-out evaluation the held-out target is drawn from this same skewed
> distribution, so a static popularity list is an unusually strong baseline. A personalized model that
> spreads probability mass across the catalogue is penalized relative to one that always guesses the
> head. Section 6.7 shows that explicitly correcting for this does not close the gap.

> **Note on a number you may remember:** an earlier run recorded popularity Hit@10 as 0.0654. That
> used `maxlen=100`; the 0.0587 above uses `maxlen=150`, matching the Transformer training and
> evaluation protocol exactly. **Use 0.0587** — comparing against the 0.0654 figure would be an
> unmatched-protocol comparison.

---

## Change 7 — NEW SECTION §6.6: Head/Tail Segmentation and Significance Testing

Reviewer 2 asked for "segmented performance analysis of Hit@10 across item popularity percentiles";
Reviewer 3 asked for "statistical significance testing". This section answers both.

```latex
\subsection{Segmented Performance and Statistical Significance}
```

Table 6 — Head vs. tail Hit@10 (head = users whose held-out target is in the top 20% of items by
frequency; 6,213 head users, 963 tail users):

| Model                  | Overall | Head (n=6,213) | Tail (n=963) |
| ---------------------- | ------- | -------------- | ------------ |
| Random                 | 0.00095 | 0.00099        | 0.00070      |
| Popularity             | 0.05867 | 0.06776        | **0.00000**  |
| A2 ID-Transformer      | 0.01115 | 0.01288        | **0.00000**  |
| B2 LLM-Transformer     | 0.01157 | 0.01320        | 0.00104      |
| B2-Gen LLM-Transformer | 0.01310 | 0.01497        | 0.00104      |

Table 7 — Paired bootstrap significance on Hit@10 (10,000 resamples):

| Comparison          | Δ Hit@10     | 95% CI                 | p         | Significant |
| ------------------- | ------------ | ---------------------- | --------- | ----------- |
| A2 → B2             | +0.00042     | [−0.0031, +0.0038]     | 0.816     | No          |
| **B2 → B2-Gen**     | **+0.00153** | **[+0.0004, +0.0026]** | **0.008** | **Yes**     |
| A2 → B2-Gen         | +0.00195     | [−0.0017, +0.0054]     | 0.301     | No          |
| Random → A2         | +0.01020     | [+0.0079, +0.0127]     | <0.0001   | Yes         |
| Popularity → A2     | −0.04752     | [−0.0534, −0.0417]     | <0.0001   | Yes (worse) |
| Popularity → B2-Gen | −0.04557     | [−0.0516, −0.0394]     | <0.0001   | Yes (worse) |

Body text — **this must be honest about the tail result**:

> The generative summarization step yields a statistically significant improvement over raw
> concatenation (Δ = +0.00153, 95% CI [+0.0004, +0.0026], p = 0.008), directly answering the question
> of whether generative compression contributes beyond raw profile text. The broader A2 → B2-Gen
> contrast is directionally consistent but not significant (p = 0.301); at a base hit rate near 1%,
> the paired test lacks power to resolve a difference of this size, and we do not claim it.
>
> The segmented analysis produces a result that runs against our original motivation. We motivated
> semantic enhancement partly by its expected benefit for long-tail items with sparse interaction
> histories. In practice, **every** model — including the popularity heuristic — achieves
> approximately zero Hit@10 on tail targets. The LLM variants reach 0.00104 against 0.00000 for the
> ID-only Transformer, but this corresponds to a single additional hit among 963 tail users and is
> not statistically meaningful.
>
> We therefore withdraw the cold-start and long-tail claims made in our earlier framing. Under
> leave-one-out evaluation on KuaiRec, tail targets are effectively unrecoverable for every method we
> tested, and we found no evidence that semantic representations change this. Establishing whether
> LLM semantics help cold-start items requires an evaluation protocol built for it — for example
> item-cold-start splits where held-out items have no training interactions at all — which KuaiRec's
> fully-observed design does not naturally support.

> **Note:** this is the single most important edit in the document. Reviewer 2's specific complaint
> was that you motivated the work with long-tail benefits and never demonstrated them. Claiming a
> tail benefit off a 1-user difference would be far more damaging than withdrawing the claim.

---

## Change 8 — NEW SECTION §6.7: Popularity Debiasing (Negative Result)

This replaces the indefensible §6.5 claim that "LLM augmentation neither harms nor improves
diversity" backed by three identical coverage numbers.

```latex
\subsection{Attempted Popularity Debiasing: A Negative Result}
```

> Given that all variants underperform a popularity heuristic while achieving near-zero tail
> coverage, we tested two standard corrections. Neither worked, and we report both.
>
> **Popularity-weighted negative sampling.** Under uniform negative sampling, popular items appear
> frequently as positives but are rarely presented as negatives, so their embeddings can become
> generic high-scoring attractors. We retrained all three Transformer variants sampling negatives from
> a dampened popularity distribution ($p_i \propto f_i^{0.75}$, following word2vec), forcing the model
> to discriminate targets from popular decoys.
>
> The intervention degraded overall performance substantially: Hit@10 fell from 0.01115 to 0.00390
> (A2), 0.01157 to 0.00139 (B2), and 0.01310 to 0.00153 (B2-Gen). Tail Hit@10 rose only from 0.00000
> to 0.00104 for A2 and was unchanged for the LLM variants. The intervention also inverted the model
> ordering: under popularity-weighted negatives the ID-only A2 significantly _outperforms_ both LLM
> variants (p = 0.005), the reverse of the uniform-sampling result.
>
> **Post-hoc score debiasing.** We separately swept a post-hoc correction dividing each item score by
> $f_i^{\alpha}$ for $\alpha \in [0, 3]$. Any $\alpha \geq 0.1$ raises tail Hit@10 from 0.00000 to
> approximately 0.0066 while driving head Hit@10 to 0.00000, with overall Hit@10 falling roughly an
> order of magnitude. The exchange rate between head and tail accuracy is strictly unfavourable at
> every setting tested.
>
> We conclude that the head concentration is a structural property of the KuaiRec leave-one-out
> protocol rather than a correctable training artefact. Because held-out targets follow the same
> head-skewed distribution as training data, any mechanism that suppresses head items suppresses
> correct predictions in proportion. We report these results because the alternative — presenting only
> the uniform-sampling configuration — would misrepresent the robustness of the ranking.

Optional table (Table 8), if space allows:

| Model                  | Uniform negatives | Pop-weighted negatives | Change |
| ---------------------- | ----------------- | ---------------------- | ------ |
| A2 ID-Transformer      | 0.01115           | 0.00390                | −65%   |
| B2 LLM-Transformer     | 0.01157           | 0.00139                | −88%   |
| B2-Gen LLM-Transformer | 0.01310           | 0.00153                | −88%   |

---

## Change 9 — §6.5 Recommendation Diversity — FIX THE DISPROVEN CLAIM

Reviewer 2: _"Section 6.5 reveals that all three sequence models achieve the exact same item coverage
(21.16%) and identical popularity bias scores (0.188). The authors' claim that this mitigates bias is
empirically disproven by their own diversity results."_

The three identical numbers were an artefact — they were read from a stale committed
`metrics.json` from an older 5-epoch small_matrix run, not computed per model. **Do not reuse them.**

Either (a) recompute coverage and Gini per variant from
`LLM-rec/outputs/eval_results/<model>/recommendations.jsonl` and report the real per-model values, or
(b) drop the diversity subsection and fold the discussion into the new §6.7, which addresses
popularity bias with far stronger evidence.

**Recommended: option (b).** §6.7 covers the same ground with actual experiments. Keeping a weak
diversity table invites the same criticism twice.

Whichever you choose, **delete this sentence** — it is the specific claim Reviewer 2 called
empirically disproven:

> ~~"indicating that LLM augmentation neither harms nor improves recommendation diversity"~~

---

## Change 10 — §7 Discussion — REWRITE ALL FIVE BULLETS

Every bullet contains a number or claim that no longer holds.

```latex
\begin{itemize}
  \item \textbf{Convergence changes the conclusion.} At 5 epochs the raw LLM-MLP (B1)
  underperformed the ID baseline, and the LLM-Transformer appeared to gain 220\% Hit@10.
  Neither survives training to convergence on the full matrix: B1 now beats A1 by 8.8\%,
  and the Transformer gain falls to 17.5\% and loses significance. Short-schedule
  comparisons of representation strategies can invert the true ordering.

  \item \textbf{Generative summarization is the robust contribution.} Raw user profiles
  (583 tokens) are 78\% truncated by the 128-token encoder limit. Mistral-7B summaries
  ($\sim$60 tokens) fit entirely within it, improving MSE by 1.8\% over raw concatenation
  and Hit@10 by 13.3\% ($p = 0.008$). This is the only contrast that is statistically
  significant in both tracks.

  \item \textbf{Absolute ranking performance remains below a popularity heuristic.}
  All neural variants beat random by 11.7--13.8$\times$ but reach only 22\% of the
  popularity baseline's Hit@10. Neither popularity-weighted negative sampling nor
  post-hoc score debiasing closes this gap; both degrade overall accuracy. We attribute
  this to the head concentration of KuaiRec's leave-one-out protocol.

  \item \textbf{No evidence for long-tail benefit.} All methods, including the popularity
  heuristic, score approximately zero Hit@10 on tail targets. We withdraw the cold-start
  motivation as unsupported by this evaluation and identify item-cold-start splits as the
  protocol required to test it properly.

  \item \textbf{Scale note.} MSE values ($\sim$2.6--2.9) reflect watch\_ratio clipped to
  $[0, 5.0]$, not normalized to $[0,1]$ as in some prior work, and are not directly
  comparable to published figures on other scales.
\end{itemize}
```

---

## Change 11 — §8 Conclusion — REWRITE

Delete: "the LLM-Transformer (B2) achieves 220% higher Hit@10 than the ID-Transformer (A2)",
"2.9% on MSE", "whereas the raw LLM-MLP (B1) underperforms without it", and "Diversity analysis shows
that semantic enhancement does not significantly harm recommendation breadth".

Replacement:

> This paper investigates generative semantic representations for short-video recommendation on
> KuaiRec. We construct item-side and user-side LLM semantic representations, integrate them into
> standard recommendation architectures, and evaluate six variants trained to convergence on the full
> big_matrix with significance testing against heuristic baselines.
>
> Three findings emerge. First, semantic augmentation improves watch-ratio regression monotonically:
> raw semantic concatenation reduces MSE by 8.8% over the ID-only baseline, and generative
> summarization adds a further 1.8%, for a total reduction of 10.4%. Second, generative profile
> compression significantly outperforms raw concatenation on sequential ranking (+13.3% Hit@10,
> p = 0.008), confirming that the 128-token truncation bottleneck is a real constraint and that
> LLM summarization is an effective remedy. Third — and contrary to our earlier framing — semantic
> augmentation does not produce a statistically significant improvement over the ID-only Transformer
> at this scale, all variants remain below a trivial popularity heuristic, and no method achieves
> non-trivial long-tail coverage.
>
> We further report that two standard debiasing interventions, popularity-weighted negative sampling
> and post-hoc score correction, both degrade overall accuracy without meaningfully improving tail
> coverage, indicating that head concentration under leave-one-out evaluation on KuaiRec is
> structural rather than a training artefact.
>
> Future work should pursue item-cold-start evaluation protocols capable of testing the long-tail
> hypothesis directly, cross-modal fusion strategies beyond concatenation, and evaluation on datasets
> whose held-out distribution is less head-concentrated than KuaiRec's.

---

## Change 12 — References (Reviewer 2, specific requests)

1. **Deduplicate [4] and [12]** — both are Reimers & Gurevych 2019 (Sentence-BERT). Keep one,
   renumber all citations.
2. **Replace [3]** — Anh Tran, _Bachelor's thesis_, cited to define social media video optimization.
   Reviewer 2 called this out by name. Replace with a peer-reviewed short-video recommendation paper.
3. **Replace [11]** — R. Ungruh, _Master's thesis_, cited for popularity bias. Replace with, e.g.,
   Abdollahpouri et al., _Managing Popularity Bias in Recommender Systems with Personalized Re-ranking_
   (FLAIRS 2019), or Zhu et al., _Popularity-Opportunity Bias in Collaborative Filtering_ (WSDM 2021).
4. **Add the missing major baselines** Reviewer 1 listed as evidence of limited engagement:
   - Guo et al., _DeepFM_ (IJCAI 2017)
   - Cheng et al., _Wide & Deep Learning for Recommender Systems_ (DLRS 2016)
   - Geng et al., _P5: Recommendation as Language Processing_ (RecSys 2022)
   - Bao et al., _TALLRec_ (RecSys 2023)
   - Kang & McAuley, _SASRec_ (ICDM 2018) — currently named in §2.1 but not cited
   - Hidasi et al., _GRU4Rec_ (ICLR 2016) — same
5. **Address the TALLRec number.** Reviewer 1 wrote that "TALLRec based variants have 0.558 Hit@10 on
   KuaiRec." That is a binary like/dislike classification task, not full-catalogue ranking over 10,727
   items, so it is not comparable to your Hit@10. Add one sentence in Related Work making the
   distinction explicit — otherwise the same reviewer will raise it again.

---

## Change 13 — Figures to Regenerate

`LLM-rec/src/generate_paper_figures.py` still hard-codes the old 5-epoch small_matrix numbers.
It must be updated before regenerating anything.

- **Figure 2** (MLP bar chart) — new MSE/RMSE values; caption must say big_matrix
  (7,176 users, 10,727 items), not small_matrix (1,411 / 3,327).
- **Figure 3** (ablation val loss) — new values; note that Transformer val loss no longer tracks
  Hit@10 ordering.
- **Figure 4** (val InfoNCE per epoch) — **caption is now wrong.** It claims B2/B2-Gen "converge
  significantly faster than A2… and reach a lower loss floor." At 40 epochs A2 reaches the _lowest_
  val loss (1.4102 vs 1.4793 vs 1.5266). Rewrite the caption to describe 40-epoch curves and drop the
  "lower loss floor" claim.
- **New Figure 5 (recommended)** — head vs. tail Hit@10 grouped bars across all five methods
  (random, popularity, A2, B2, B2-Gen). This is the visual answer to Reviewer 2's segmentation
  request and makes the tail finding immediately legible.

---

## Quick Checklist

| #   | Change                                                                          | Driven by  |
| --- | ------------------------------------------------------------------------------- | ---------- |
| 1   | Retitle, rewrite abstract, strip ad framing throughout                          | R1, R2, R3 |
| 2   | §6.1 → big_matrix, 40 epochs, + negative sampling paragraph                     | R1, R3     |
| 3   | Table 2 + §6.2 new MLP numbers, monotonic story                                 | R1         |
| 4   | Table 3 + §6.3 new Transformer numbers, retract 220%                            | R1, R2     |
| 5   | Table 4 full ablation + val-loss caveat footnote                                | —          |
| 6   | NEW §6.5 heuristic baselines                                                    | R1, R3     |
| 7   | NEW §6.6 head/tail + significance, withdraw tail claim                          | R2, R3     |
| 8   | NEW §6.7 debiasing negative result                                              | R2         |
| 9   | Fix/remove disproven diversity claim                                            | R2         |
| 10  | §7 Discussion — all five bullets                                                | —          |
| 11  | §8 Conclusion rewrite                                                           | —          |
| 12  | References: dedupe, drop theses, add DeepFM/Wide&Deep/P5/TALLRec/SASRec/GRU4Rec | R1, R2     |
| 13  | Regenerate all figures; fix Figure 4 caption                                    | —          |

---

## One Decision You Need To Make

**Which Transformer results are the headline?**

- **Option A (recommended):** uniform negatives as the main result (Tables 3, 6, 7), with
  popularity-weighted negatives as the §6.7 negative-result ablation. Preserves the monotonic
  A2 < B2 < B2-Gen story and the one significant contrast (B2 → B2-Gen, p = 0.008).
- **Option B:** popularity-weighted negatives as the main result. More defensible as a _training_
  choice, but it inverts your conclusion — ID-only A2 significantly beats both LLM variants — which
  contradicts the paper's central thesis.

Option A is both the stronger paper and the honest one, **provided §6.7 reports Option B's outcome in
full**. Presenting Option A while omitting the popularity-weighted result would be cherry-picking, and
the two configurations disagree about the paper's main claim.
