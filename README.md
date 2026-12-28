# E000076 — Catastrophic forgetting of ternary (latent-weight) CNNs against dense CNNs of the same size on Split CIFAR-10

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000076 |
| Techniques | absmean ternary weights (BitNet b1.58) with straight-through latent weights, Split CIFAR-10 task-incremental learning, plain fine-tuning without replay, forgetting (backward transfer) and learning accuracy, independent tuning draws per arm, same-length tuning |
| References | [1], [2], [3], [4] |
| Pros / cons | + Pre-registered thresholds and full protocol with 20 seeds: two arms of identical architecture and parameter count, each tuned with 12 independent trials of 3 tuning seeds at the final length, selection on final average accuracy and never on forgetting, Holm over two one-sided contrasts; Reports the full accuracy matrices, so the forgetting of each task can be read, and shows that the learning cost of the ternary CNN (-1.1 pp) is inside the non-inferiority margin; Shows that on this benchmark plain fine-tuning forgets about 30 pp for both networks and that the ternary latent weights give no reliable protection (+1.9 pp, interval -1.3 to +5.1) / − The forgetting contrast is inconclusive: its interval [-1.26, +5.07] includes zero and the 3 pp margin, because the seed-to-seed spread of forgetting is large (4.5 to 5.3 pp) with 20 seeds; One small CNN, one task order and class pairing, task-incremental setting with plain fine-tuning and a restarted optimizer per task; no claim about class-incremental learning, replay, regularisation methods or larger networks; Each arm is tuned for final accuracy and the selected learning rate and weight decay differ strongly (weight decay 0.00013 against 0.080), so a forgetting difference mixes the head-independent quantization with its configuration |
| Potential benefits | Evidence that ternary latent weights alone are not a reliable protection against catastrophic forgetting under plain fine-tuning (about 2 pp less forgetting at best, interval from -1.3 to +5.1 pp), and a measured learning cost of about 1 pp, which helps decide whether a ternary network needs the same continual-learning methods as a dense one |
| Processing time | 00:41:03 |
| Conclusion | H1 is not supported, in line with my expectation of about 25%: on Split CIFAR-10 (5 tasks of 2 classes, task-incremental, plain fine-tuning, 20 seeds per arm, each arm tuned with 12 independent trials of 3 tuning seeds for final average accuracy) the absmean-ternary CNN does not forget at least 3 pp less than the dense CNN of the same architecture: forgetting is 28.34 +- 4.52 pp for the ternary CNN and 30.24 +- 5.32 pp for the dense CNN, a difference of +1.90 pp [-1.26, +5.07] (one-sided Holm p = 0.76), so the interval includes both no difference and the 3 pp margin and the result is inconclusive rather than negative. The non-inferiority of learning is shown (C2: the ternary CNN learns each new task -1.11 pp [-1.25, -0.96] relative to the dense CNN, above the -2.0 pp margin, Holm p < 1e-14). Exploratory: final average accuracy is equal (70.57 against 70.15, +0.42 pp [-2.12, +2.95]); both networks forget a lot (about 30 pp, more than my expectation of 10 to 25 pp), with the first two tasks falling to 54 to 58% (near-chance for a 2-way task is 50%); the seed-to-seed standard deviation of forgetting is 4.5 to 5.3 pp. Limits: one small CNN, one task order, task-incremental with plain fine-tuning and a restarted optimizer, no replay or regularisation; each arm is tuned for final accuracy (selected learning rates 0.00048 and 0.00035, weight decay 0.00013 against 0.080), so a forgetting difference mixes the arithmetic with the configuration. |
| Concluded on | 2026-12-27 |
| Fields that may benefit | continual learning, low-bit neural networks, image classification |
| Relevance at conclusion | 2.03N 2 · E 2 · R 3 · T 1.25 · A 1 · C 3 |
| Relevance at last commit | 2.03N 2 · E 2 · R 3 · T 1.25 · A 1 · C 3 |
| DOI (Zenodo) | [10.5281/zenodo.25722109](https://doi.org/10.5281/zenodo.25722109) (all versions); v1.0.0: [10.5281/zenodo.25722110](https://doi.org/10.5281/zenodo.25722110) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000076](https://huggingface.co/datasets/Vigomba/experimentsAI-E000076) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-27 · ERS at conclusion: 2.03 · ERS at last commit: 2.03 · Total processing time: 00:41:03 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · Queue of 2026-12-23 (completing the count) · Plan pre-registered by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000076` before the first tuning run. `derived_from`: E000007.

## 1. Intention and hypothesis

In a ternary network trained with a straight-through estimator, each ternary weight is the rounded image of a full-precision latent weight; small gradient updates move the latent weight without changing the ternary value until it crosses a threshold. This may make the network more stable against overwriting by a new task (the latent weight acts as a memory of importance, as argued for binary synapses [1]) or not: ordinary binarized networks were reported to forget about as much as full-precision ones [1]. The two searches of 2026-12-27 found continual-learning work on binary networks with replay or metaplasticity [1, 2] and Split CIFAR-10 baselines [3], but no matched comparison of plain fine-tuning forgetting of a ternary network against a dense one of the same architecture.

- **Data and protocol:** Split CIFAR-10 into 5 tasks of 2 classes in the class order (0,1), (2,3), (4,5), (6,7), (8,9); task-incremental (the task identity is known at test time and each task has its own full-precision 2-way head, 256 x 2 weights); the tasks are learned in this order with plain fine-tuning: no replay, no regularisation, no parameter isolation; 10 epochs per task with a fresh AdamW and one-cycle schedule (15% warm-up) for every task, batch 256, flip-and-crop augmentation, bf16 autocast. The shared trunk and the 2-layer head of width 256 are the CNN of E000007 (conv 64-64-128-128 with batch norm and max-pooling); in the ternary arm every layer except the first convolution and the task heads has absmean-ternary weights (BitNet b1.58 quantizer, STE); the two arms have **identical architecture and parameter count** (what the queue entry calls "equal parameters").
- **Metrics:** R[i][j] = accuracy (%) on task j after training task i. Learning accuracy LA = mean_j R[j][j]; final accuracy ACC = mean_j R[5][j]; forgetting F = mean over j = 1..4 of (R[j][j] - R[5][j]) (positive = forgetting).
- **Tuning (equal budget per arm, same length as the final run):** 12 independent random-search trials per arm (own random stream; lr log-U[3e-4, 1e-2], weight decay log-U[1e-5, 0.1], head-initialization multiplier log-U[0.1, 3]), each with 3 tuning seeds (1000, 1001, 1002) on the 45 000/5 000 split (permutation seed 12345); score = ACC on the hold-out (mean accuracy of the five tasks after the last task); **forgetting is never used for selection**. 2 x 12 x 3 = 72 tuning runs.
- **Final runs:** 20 seeds per arm (0 to 19), the full 50 000-image training set (10 000 per task), accuracy on the 10 000-image test set; a diverged run is scored at chance (50%) and counted. 40 final runs.
- **Confirmatory (Holm over 2):** **C1**: F(dense) - F(ternary) > +3.0 pp (the ternary network forgets at least 3 pp less; one-sided Welch-Satterthwaite test, H0: difference <= 3.0). **C2**: LA(ternary) - LA(dense) > -2.0 pp (non-inferiority of learning; one-sided, H0: difference <= -2.0). **H1** = C1 and C2 both shown. The margins are the queue entry's.
- **Exploratory (uncorrected):** final accuracy ACC difference, the accuracy matrices.
- **Expectation written before the run:** plain fine-tuning with a restarted one-cycle schedule on 2-way tasks forgets a lot in the dense CNN (I expect F of about 10 to 25 pp); the ternary network with latent weights may forget a little less or about the same; the shared batch-norm statistics are overwritten in both arms. I put H1 at about 25%.
- **Disclosure:** the analysis was tested on synthetic data; after the first commit of the code and before the commit of this README and before any tuning or final run I ran a 1-epoch test of each arm with one fixed untuned configuration (logged, not used for any decision); I know the results of E000074, E000078 and E000082 (other uses of this CNN).
- **Literature (two real searches, 2026-12-27):** forgetting in binary and ternary networks with replay or metaplasticity [1, 2]; Split CIFAR-10 task-incremental baselines [3]; no matched plain fine-tuning comparison for ternary against dense was found.

## 2. Methodology

### 2.1 Data
CIFAR-10 (about 170 MB), downloaded by torchvision on first use; the tasks are formed in `src/main.py`.

### 2.2 Models and schedule
As described above (`src/model.py`, `src/data.py`, `src/main.py`).

### 2.3 Reproduce
```bash
cd experiments/E000076-ternary-vs-dense-forgetting
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.4 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`). 40 final runs (20 seeds in each of 2 arms), 0 diverged; 2 arms x 12 trials x 3 tuning seeds = 72 tuning runs at 10 epochs per task; tuned configurations in `configs/best_*.yaml`.

### 3.1 Forgetting, learning accuracy and the confirmatory contrasts

Split CIFAR-10 (5 tasks, task-incremental, plain fine-tuning), test accuracy (%), 20 seeds per arm, mean +- std

| Arm | Learning acc. LA | Final acc. ACC | Forgetting F | s / run | Diverged | Tuning best val / median val |
|---|---|---|---|---|---|---|
| fp | 94.35 +- 0.20 | 70.15 +- 4.29 | 30.24 +- 5.32 | 25 | 0 | 70.17 / 67.38 |
| absmean | 93.24 +- 0.25 | 70.57 +- 3.59 | 28.34 +- 4.52 | 23 | 0 | 70.38 / 64.96 |

Confirmatory contrasts (Holm over 2)

| Contrast | Estimate [95% CI] (pp) | p (one-sided) | p (Holm) | Shown? |
|---|---|---|---|---|
| C1: F(fp) - F(absmean), need > +3.0 | +1.90 [-1.26, +5.07] | 0.7567 | 0.7567 | no |
| C2: LA(absmean) - LA(fp), need > -2.0 | -1.11 [-1.25, -0.96] | 4.194e-15 | 8.388e-15 | yes |

H1 (C1 and C2 both shown): **not supported**

Exploratory (uncorrected, 95% CI, pp)

| Quantity | fp - absmean |
|---|---|
| final_acc (absmean - fp) | +0.42 [-2.12, +2.95] |
| forgetting (fp - absmean) | +1.90 [-1.26, +5.07] |
| learning_acc (absmean - fp) | -1.11 [-1.25, -0.96] |

Mean accuracy matrix R[i][j] after training task i (rows) on task j (columns), percent

fp:

| after task | t1 | t2 | t3 | t4 | t5 |
|---|---|---|---|---|---|
| 1 | 96.4 |  |  |  |  |
| 2 | 79.9 | 87.9 |  |  |  |
| 3 | 72.4 | 70.5 | 92.9 |  |  |
| 4 | 65.3 | 63.0 | 80.3 | 97.7 |  |
| 5 | 54.3 | 55.9 | 68.8 | 75.0 | 96.8 |

absmean:

| after task | t1 | t2 | t3 | t4 | t5 |
|---|---|---|---|---|---|
| 1 | 95.5 |  |  |  |  |
| 2 | 77.9 | 86.4 |  |  |  |
| 3 | 73.7 | 68.5 | 91.1 |  |  |
| 4 | 67.1 | 64.5 | 76.6 | 97.0 |  |
| 5 | 54.6 | 58.3 | 66.9 | 76.9 | 96.2 |



**Reading by the pre-registered rule:** C2 (non-inferiority of learning) is **shown** and C1 (forgetting at least 3 pp lower) is **not shown** (Holm p = 0.76), so **H1 is not supported**. The forgetting interval [-1.26, +5.07] includes zero and the 3 pp margin: the result is inconclusive about a small protective effect, and rules out a large one (more than 5.1 pp). My expectation was H1 at about 25%; the dense CNN forgot more than my expectation of 10 to 25 pp.

### 3.2 Exploratory comparisons (uncorrected)
- Final average accuracy after the fifth task: 70.57 +- 3.59 (ternary) against 70.15 +- 4.29 (dense), +0.42 pp [-2.12, +2.95]; equal within noise.
- Accuracy matrices: after the fifth task the first four tasks fall to 54.3, 55.9, 68.8 and 75.0% in the dense CNN and 54.6, 58.3, 66.9 and 76.9% in the ternary CNN (chance for a 2-way task is 50%), so forgetting is concentrated in the oldest tasks for both.
- The seed-to-seed standard deviation of forgetting is 5.3 pp (dense) and 4.5 pp (ternary), which sets the width of the interval.
- Learning accuracy: 94.35 +- 0.20 (dense) against 93.24 +- 0.25 (ternary): the ternary network learns each new task about 1.1 pp worse.
- Tuned configurations: learning rate 0.00048 (dense) and 0.00035 (ternary), weight decay 0.00013 and 0.080, head multiplier 2.24 and 0.87; the median tuning scores are 67.4 and 65.0 against the best 70.2 and 70.4.
- Seconds per run: 25 (dense) and 23 (ternary).

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 20 final seeds vary the initialization, the order of the training batches and the augmentation draws; the task order and the class pairs are fixed, so the intervals do not cover other task orders or class pairings. The tuning seeds vary the same things on a fixed split of the training images (45 000/5 000 hold-out).
- **Tuning.** Each arm has its own 12 independent tuning draws with 3 tuning seeds at the same length as its final run, tuned for the final average accuracy; the selected learning rate and weight decay differ between arms and strongly affect forgetting (a small learning rate or large weight decay changes both stability and plasticity), so a forgetting difference mixes the arithmetic of ternary weights with its tuned configuration.
- **Scope.** Task-incremental (the task is known), a 2-way head per task, plain fine-tuning with a restarted optimizer; no claim about class-incremental learning, replay, regularisation-based methods or other networks; one small CNN, one dataset, one task order.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Results-time caveats.** The seed-to-seed spread of forgetting (4.5 to 5.3 pp) makes the one-sided test against a 3 pp margin weak with 20 seeds; the selected weight decay differs by a factor of 600 between arms, so a forgetting difference mixes the quantization with the configuration; both networks forget about 30 pp, so a method with replay or regularisation would change the picture; one task order only.

### 3.5 Findings registered
- **F-211 (negative):** the ternary CNN did not forget at least 3 pp less than the dense CNN under plain fine-tuning on Split CIFAR-10 (+1.90 pp [-1.26, +5.07]; H1 not supported, inconclusive).
- **F-212 (positive):** the ternary CNN learns each new task 1.1 pp worse than the dense CNN, inside the 2.0 pp non-inferiority margin, and the final average accuracies are equal (exploratory).

## 4. Paper draft

**Abstract.** Ternary networks trained with latent full-precision weights have been argued to resist catastrophic forgetting, but binarized networks were reported to forget as much as full-precision ones. On Split CIFAR-10 (five 2-class tasks, task-incremental, plain fine-tuning without replay) we compared a dense CNN with an absmean-ternary CNN of identical architecture, each tuned for final accuracy with 12 independent trials of 3 tuning seeds and run on 20 seeds. Forgetting was 30.2 +- 5.3 pp for the dense CNN and 28.3 +- 4.5 pp for the ternary CNN, a difference of 1.9 pp [-1.3, +5.1] that neither reaches the pre-registered 3 pp margin nor excludes zero, while the ternary CNN learned each task 1.1 pp worse, inside the non-inferiority margin. Final average accuracy was equal. Scope is one small CNN, one task order and plain fine-tuning.

**Discussion.** The latent full-precision weights of a straight-through ternary network were the motivation for expecting less forgetting. The data do not show a reliable effect: the point estimate is 1.9 pp less forgetting with an interval of -1.3 to +5.1 pp, and both networks lose about 30 pp on the oldest tasks. Plain fine-tuning with a restarted optimizer is the harshest setting and was used by design; the batch-norm statistics are shared across tasks and are overwritten in both arms. The tuning for final accuracy selected a low learning rate in both arms, and a configuration tuned for stability could change the picture.

**Conclusion.** Under plain fine-tuning on Split CIFAR-10, an absmean-ternary CNN forgets 1.9 pp less than the dense CNN of the same architecture (not distinguishable from zero and not shown to reach 3 pp) and learns each task 1.1 pp worse; ternary weights alone are not a reliable protection against catastrophic forgetting.

## 5. Relevance score

Both dates: 2026-12-27. Scored from scratch for this experiment against the rubric anchors, re-read before scoring (N: "known method on a new dataset" = 1 and "combination not found in a documented literature search" = 3; a known question for binary networks, with only the matched ternary comparison new, so 2.0; E: full protocol with 20 seeds, learning non-inferiority shown but the forgetting contrast inconclusive with a large spread, one benchmark, so 2.0; R: "one-command reproduction, pinned environment" = 3, no clean-clone run, so 3.0; A: "gain only in a narrow toy setting" = 1 and "10% gain on a standard benchmark" = 3; no gain from ternary weights in continual learning in one small setting, scored 1.0; C: "active topic" = 3, scored 3.0). Hand computation: 0.25·2.0 + 0.25·2.0 + 0.15·3.0 + 0.10·1.25 + 0.15·1.0 + 0.10·3.0 = 0.500 + 0.500 + 0.450 + 0.125 + 0.150 + 0.300 = 2.025. ERS = **2.03** (N 2.0, E 2.0, R 3.0, T 1.25, A 1.0, C 3.0).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.0 | The two 2026-12-27 searches (snippet-level) found continual-learning work on binarized networks with metaplasticity or replay (arXiv:2003.03533, 2101.07592, 2503.07107) and Split CIFAR-10 fine-tuning baselines, but no matched plain fine-tuning comparison of a ternary network against a dense one of the same architecture: a known question for binary networks on a combination the searches did not find for ternary weights, with the known question about binary networks limiting the novelty: 2.0. |
| E evidence | 2.0 | Full protocol (20 seeds, 12 trials x 3 tuning seeds per arm); the non-inferiority of learning is shown (Holm p < 1e-14) but the forgetting contrast is inconclusive (+1.90 pp [-1.26, +5.07], Holm p = 0.76), with a large seed-to-seed spread of forgetting, one small CNN, one task order and one benchmark, so 2.0. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first run (commit 7e590ebe); one-command script; CIFAR-10 downloads from the standard source and the tasks are built deterministically in the code; 00:41:03 of summed run time; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory experiment on a small CNN; no application. |
| A applicability | 1.0 | No practical gain: the ternary CNN does not forget reliably less than the dense CNN under plain fine-tuning (+1.9 pp, interval -1.3 to +5.1) and learns each task 1.1 pp worse, so a continual-learning setting gains nothing from ternary weights alone; one small CNN, one task order, task-incremental, so a narrow negative-leaning hint: 1.0. |
| C timeliness | 3.0 | Continual learning and its interaction with low-bit networks are active topics (the searches returned 2025 and 2026 papers on binary networks with replay, quantized training and forgetting, and Split CIFAR-10 methods): 3.0. |

Search queries: "catastrophic forgetting in binary or ternary quantized neural networks continual learning latent weights forgetting compared to full precision"; "Split CIFAR-10 task-incremental fine-tuning baseline forgetting backward transfer weight decay low precision weights stability plasticity".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-27: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000051 | 2.0 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 2.35 |
| E000052 | 1.0 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.15 |
| E000057 | 2.0 | 4.0 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.60 |
| E000061 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 4.0 | 2.25 |
| E000074 | 2.0 | 3.0 | 3.0 | 3 | 1.25 | 1.5 | 2.5 | 2.30 |
| **E000076 (this)** | 2.0 | 2.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.03 |

- WARN: R: sentence identical to E000051: "no clean-clone run and no third-party reproduction...."  [+2 more previous experiments]
- WARN: T: justification text identical to E000074

<!-- END:ers-validation -->

## 6. References
1. Synaptic Metaplasticity in Binarized Neural Networks (arXiv:2003.03533; arXiv:2101.07592).
2. Towards Experience Replay for Class-Incremental Learning in Fully-Binary Networks (arXiv:2503.07107).
3. Path-Coordinated Continual Learning with Neural Tangent Kernel-Justified Plasticity (arXiv:2511.02025).
4. E000007 (this repository), parent.
