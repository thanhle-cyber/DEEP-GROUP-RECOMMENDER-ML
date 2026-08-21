# CineMatch full experiment results

Run date: 2026-08-21

Dataset: MovieLens 100K
Protocol: per-user temporal, relevance `>= 4/5`, 100 sampled negatives/user,
Top-K = 10, seed = 42.

These are full-pipeline results, not quick-mode numbers. Raw runtime JSON files
are generated under `outputs/cinematch/` and intentionally excluded from Git.

## Individual ranking

| Model | Recall@10 | NDCG@10 | Hit Rate@10 | Coverage |
|---|---:|---:|---:|---:|
| Most Popular | 0.2527 | 0.2192 | 0.5798 | 0.1837 |
| Matrix Factorization | **0.3155** | **0.2852** | **0.6643** | 0.4958 |
| GMF | 0.2635 | 0.2417 | 0.6226 | **0.7610** |
| NCF | 0.2002 | 0.1763 | 0.5274 | 0.2360 |
| Hybrid NCF without text | 0.2489 | 0.2195 | 0.6048 | 0.4423 |
| Hybrid NCF with text | 0.2147 | 0.1873 | 0.5643 | 0.4887 |

Users evaluated: 840 users with at least one relevant held-out item.

### RQ1 conclusion

Hybrid NCF did **not** improve Recall@10 or NDCG@10 over classical Matrix
Factorization in this protocol. MF is the strongest current model. Likely
contributors include the small dataset, synthetic/weak text signal, sparse
metadata and the fact that the current objective optimizes explicit-rating MSE
rather than a pairwise/listwise ranking loss.

## Cold-start text ablation

Cohort selection happened before feature creation and training. Each selected
user was restricted to the first five time-ordered training ratings.

| Variant | Recall@10 | NDCG@10 | Hit Rate@10 | Coverage |
|---|---:|---:|---:|---:|
| Without text | **0.2190** | **0.1712** | 0.5269 | **0.2955** |
| With text | 0.2038 | 0.1649 | 0.5269 | 0.2788 |

Cohort: 189 users; 167 had a relevant held-out item and entered the metric
denominator.

### RQ2 conclusion

Text did **not** improve cold-start ranking in this simulation. This is not
evidence that natural Vietnamese onboarding text is useless: MovieLens has no
such field, so preference sentences were derived from liked **training genres**
and contain little information beyond the structured history vector. A user
study or real onboarding dataset is required for an external-validity claim.

## Group aggregation

2,500 held-out item-anchored groups, sizes 2–5:

| Strategy | Avg satisfaction | Min satisfaction | Disagreement | Retained |
|---|---:|---:|---:|---:|
| Average | 3.2652 | 2.3136 | 0.7854 | 100% |
| Least Misery | 3.2652 | 2.3136 | 0.7854 | 100% |
| Average Without Misery | **3.5625** | **2.6568** | **0.7414** | 67.72% |

### RQ3 conclusion

At threshold `2.5/5`, Average Without Misery raises minimum satisfaction from
2.3136 to 2.6568 and lowers disagreement, but rejects 32.28% of candidate group
samples. The improvement is therefore a quality/coverage trade-off, not a free
gain.

Least Misery does not filter samples in this item-anchored evaluation, so its
satisfaction columns equal Average. Its distinct effect must be demonstrated
in the application Top-10 ranking or a group dataset where every group has
ground truth for multiple common candidates.

## Reproduction commands

```bash
python scripts/evaluate_cinematch.py
python scripts/train_hybrid.py --without-text --output artifacts/hybrid_ncf_without_text.pt
python scripts/train_hybrid.py --output artifacts/hybrid_ncf_v1.pt
python scripts/cold_start_ablation.py --observed-ratings 5
python scripts/evaluate_group_strategies.py --artifact artifacts/hybrid_ncf_v1.pt
```

Do not compare these numbers with quick-mode outputs, random-split legacy
metrics or a different negative-sampling count.
