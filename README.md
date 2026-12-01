# Driving Data Curation

Which driving frames should we label, which labels can we trust, and what should
the model do with inputs it has never seen? This repo answers those questions
with small, controlled experiments on real traffic-sign crops from driving video
(GTSRB: 43 sign classes, 26,640 train / 12,630 test images). Every number below
comes from `results/*.json` produced by the scripts in this repo, averaged over
3 seeds (mean ± std).

| Question | Methods compared |
|---|---|
| Which unlabeled frames should we label next? | random, entropy, margin, core-set, BADGE |
| Can the model flag sign types it never trained on? | max softmax probability, energy, Mahalanobis |
| Can we find mislabeled training frames? | TracIn self-influence, final-epoch loss, random |
| Does easy-to-hard ordering help with few labels? | random order, curriculum, anti-curriculum |
| Can the model learn new sign types without forgetting old ones? | fine-tuning, EWC, replay buffer, joint training |

Everything runs on a laptop (Apple M-series GPU via MPS, CUDA, or CPU). The full
suite took about 1.5 hours.

## Results

### 1. Active learning: which frames to label

Start from 500 random labels, add 500 per round, retrain from scratch each round,
and score on the full test set.

| Strategy | 500 | 1,000 | 1,500 | 2,000 | 2,500 | 3,000 | 3,500 | 4,000 |
|---|---|---|---|---|---|---|---|---|
| random | 29.3 ± 2.6 | 52.8 ± 4.3 | 75.6 ± 0.6 | 87.3 ± 1.2 | 91.4 ± 0.8 | 93.4 ± 0.7 | 94.3 ± 0.9 | 95.0 ± 1.0 |
| entropy | 29.3 ± 2.6 | 47.8 ± 1.7 | 50.6 ± 3.0 | 60.5 ± 4.5 | 73.0 ± 5.9 | 86.2 ± 2.7 | 91.6 ± 1.9 | 93.3 ± 2.1 |
| margin | 29.3 ± 2.6 | 55.4 ± 5.9 | 74.2 ± 1.0 | 86.5 ± 2.2 | 91.2 ± 0.3 | 92.5 ± 1.9 | 95.4 ± 1.1 | 95.1 ± 0.2 |
| core-set | 29.3 ± 2.6 | 53.1 ± 1.1 | 68.8 ± 4.4 | 82.4 ± 0.9 | 88.1 ± 2.6 | 93.6 ± 0.6 | 95.2 ± 0.8 | **96.5 ± 0.4** |
| BADGE | 29.3 ± 2.6 | 55.2 ± 5.2 | 75.8 ± 3.4 | 86.0 ± 1.5 | 91.5 ± 0.5 | 93.8 ± 0.9 | 95.4 ± 0.5 | 96.2 ± 0.3 |

*Test accuracy (%) by number of labeled frames.*

- Margin, core-set and BADGE all matched random sampling's 4,000-label accuracy
  with **3,500 labels (12.5% fewer)**, and core-set and BADGE kept improving past it.
- **Pure entropy sampling was worse than random** for most of the curve. GTSRB is cut
  from video, so each physical sign appears in about 30 near-identical frames.
  Entropy keeps picking the same confusing sign over and over. Methods that add
  diversity (core-set, BADGE) avoid this. This is the same redundancy you get
  from consecutive frames in real driving logs.

### 2. Out-of-distribution detection: unseen sign types

Nine of the 43 classes (every 5th) are held out of training completely. The model
is trained on the other 34 classes and has to flag test images of the 9 unseen types.

| Score | AUROC (%) ↑ | FPR at 95% TPR (%) ↓ |
|---|---|---|
| max softmax probability | **95.8 ± 0.8** | **12.3 ± 1.6** |
| energy | 92.8 ± 1.3 | 17.4 ± 2.6 |
| Mahalanobis (embeddings) | 93.5 ± 1.6 | 19.0 ± 5.8 |

In-distribution accuracy: 98.6 ± 0.4%.

The simplest baseline won here. Unseen signs share shapes and colors with seen ones
(another round red sign, say), so this is *near*-OOD, where feature-space methods
like Mahalanobis often lose their edge.

### 3. Label noise and TracIn data attribution

From 8,000 training frames, 10% of the labels are flipped to a wrong class. Each method
flags 800 examples (10%), and then we retrain without them.

| Ranking | Flagged examples that were truly mislabeled (%) |
|---|---|
| TracIn self-influence (last layer, all checkpoints) | 95.6 ± 2.6 |
| final-epoch loss | **99.2 ± 0.3** |
| random | 10.3 ± 0.8 |

| Training set | Test accuracy (%) |
|---|---|
| 10% noisy labels, as is | 95.5 ± 0.5 |
| drop a random 10% | 95.6 ± 0.7 |
| drop the top 10% by TracIn self-influence | 96.1 ± 0.5 |
| clean labels (upper bound) | 96.7 ± 0.2 |

Removing TracIn-flagged frames recovered about half the gap to clean labels. With
uniform flips, plain loss is an equally good (slightly better) detector. TracIn's
advantage is attribution: it can also say *which training frames* caused a
specific test mistake (`curate.attribution.influence`).

### 4. Curriculum learning with 2,000 labels

A teacher trained on a separate 2,000-frame split scores difficulty. The student
starts on the easiest 30% and grows to 100% by mid-training.

| Ordering | Test accuracy (%) |
|---|---|
| random | **92.2 ± 0.6** |
| easy to hard (curriculum) | 89.8 ± 1.0 |
| hard to easy (anti-curriculum) | 88.6 ± 1.6 |

Curriculum did not help here. One reason is that the paced runs see fewer total
examples in the early epochs. This is a negative result, kept on purpose.

### 5. Continual learning: new sign types arrive in 4 batches

The 43 classes arrive as 4 tasks (11/11/11/10 classes, 8 epochs each) with one shared
43-way head. After every task the model is tested on all classes seen so far.

| Method | Final accuracy, all 43 classes (%) ↑ | Average forgetting (pts) ↓ |
|---|---|---|
| fine-tuning | 13.8 ± 1.9 | 93.4 ± 1.2 |
| EWC (λ = 5000) | 20.3 ± 2.2 | 94.0 ± 1.1 |
| replay buffer (1,000 frames, about 4% of the data) | **91.2 ± 0.9** | **7.8 ± 1.7** |
| joint training on all data so far (upper bound) | 97.7 ± 0.7 | 0.2 ± 0.1 |

Keeping just 1,000 old frames cut forgetting from 93 points to 8. EWC barely helped,
which matches the literature for class-incremental learning: with a shared head,
penalizing weight changes does not stop the new classes' logits from crowding out
the old ones.

## How it works

```
curate/
  data.py          GTSRB download, 32x32 uint8 cache
  model.py         small CNN with an embedding head, training loop (one-cycle LR)
  active.py        random, entropy, margin, core-set (k-center greedy), BADGE (k-means++ on gradient embeddings)
  ood.py           MSP, energy, Mahalanobis, AUROC, FPR@95
  attribution.py   TracIn self-influence and train-to-test influence on the last layer
  continual.py     reservoir replay buffer, EWC with diagonal Fisher
experiments/       one script per question, each writes results/<name>.json
tests/             unit tests: BADGE and TracIn gradients checked against autograd, OOD metrics, replay, EWC
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                       # 11 tests, a few seconds
./run_all.sh                    # all experiments + tables (about 1.5 hours)
python -m experiments.summarize # rebuild the tables from results/*.json
```

## Limits

- GTSRB crops are classification, not full-scene detection. The data questions are
  the same (redundant frames, rare classes, label noise, new classes), but the
  numbers will not transfer directly to a camera-lidar detector.
- BADGE scores a random 5,000-frame candidate subset each round to keep memory low.
- TracIn uses only the final linear layer and equal checkpoint weights.

## References

Sener & Savarese 2018 (core-set) · Ash et al. 2020 (BADGE) · Hendrycks & Gimpel 2017 (MSP) ·
Liu et al. 2020 (energy) · Lee et al. 2018 (Mahalanobis) · Pruthi et al. 2020 (TracIn) ·
Kirkpatrick et al. 2017 (EWC) · Bengio et al. 2009 (curriculum) · Stallkamp et al. 2012 (GTSRB)

MIT License.
