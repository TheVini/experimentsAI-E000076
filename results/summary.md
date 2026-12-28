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

