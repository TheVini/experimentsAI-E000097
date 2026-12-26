# E000097 — Does the accuracy penalty of ternary CNNs change with the size of the training set? CIFAR-10 at 5 000, 15 000 and 50 000 images

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000097 |
| Techniques | ternary weights (BitNet b1.58 absmean), AdamW, training-set size (data scaling), per-seed paired penalty, Welch confidence interval and TOST, independent tuning draws per cell |
| References | [1], [2], [3], [4] |
| Pros / cons | + Pre-registered design with equal tuning budget per arm and size (12 independent trials of 3 tuning seeds in each of 6 cells), the same random subset for both arms at every seed, 10 seeds with new data per seed and an equal number of optimizer steps for every size; the penalty at 50 000 images (+1.00 pp [+0.64, +1.36]) and the slope (+0.345 pp per doubling [+0.215, +0.475]) have intervals that exclude zero; Shows that the accuracy cost of ternary weights is not constant: absent at 5 000 and 15 000 images (-0.14 and +0.11 pp) and about 1 pp at the full training set, which is directly useful when deciding whether ternarization is affordable for a small data set; Reports the verdict by the rule written in advance (inconclusive: the change is probably around 1 pp but the interval reaches 0.64) and the overfitting numbers behind it (training accuracy 99.99% to 100% at 5 000 images) / − Three sizes, one CNN of about 0.3 million parameters, one optimizer (AdamW), one ternarization scheme, CIFAR-10 and 3 000 steps for every size, so the small sets are seen about 150 times and the large one about 15 times; a different step budget could move each penalty; Ten seeds give a change interval 1.0 pp wide, which is why the verdict against a 1.0 pp margin is inconclusive; tuning with 12 trials is noisy and the largest size is tuned on 45 000 images; The middle size lies 0.30 pp below the straight line between the extremes, so the penalty is not linear in log size with three points; the exact shape between 15 000 and 50 000 images is not resolved |
| Potential benefits | Indicates that ternary weights cost almost no accuracy on CIFAR-10 subsets of 5 000 to 15 000 images but about 1 pp on the full set, so small-data users can adopt ternarization with less accuracy risk |
| Processing time | 01:38:39 |
| Conclusion | H1 is not supported: the change of the ternary penalty between 5 000 and 50 000 training images is inconclusive by the pre-registered rule. Penalty (dense minus ternary test accuracy, per seed on the same subset, 10 seeds, 3 000 AdamW steps, each arm tuned per size with 12 independent trials of 3 tuning seeds): -0.14 pp [-0.52, +0.25] at 5 000 images, +0.11 [-0.09, +0.31] at 15 000 and +1.00 [+0.64, +1.36] at 50 000. Change Delta = +1.14 pp, Welch 95% CI [+0.64, +1.63], p = 0.00014: clearly above zero but the lower limit is below the 1.0 pp margin and the 90% interval [+0.73, +1.54] is not inside (-1, +1), so neither a difference of at least 1 pp nor an equivalence is shown. Secondary: slope +0.345 pp per doubling of the training set [+0.215, +0.475], +1.14 pp over the 10-fold range [+0.71, +1.58]; the middle size lies 0.30 pp below the straight line between the extremes. Exploratory: the ternary network is as accurate as the dense one at 5 000 images (76.00% against 75.86%) and 15 000 (83.60% against 83.71%) and 1.00 pp worse at 50 000 (86.72% against 87.72%); both arms fit the 5 000-image subset to 99.99% to 100% training accuracy (generalization gap 24 pp) while at 50 000 the ternary gap is 0.9 pp smaller than the dense one. No run diverged (60 final runs). The expectation written before the run (a penalty near the 0.3 pp of E000043 at 50 000 images and an inconclusive or no change) was wrong in magnitude: the 50 000-image penalty is 1.00 pp in this fixed-3 000-step protocol, three times larger than in E000043 (30 epochs, about 5 300 steps, AdamW and Muon pooled). |
| Concluded on | 2026-12-26 |
| Fields that may benefit | quantization, data efficiency |
| Relevance at conclusion | 2.55 |
| Relevance at last commit | 2.55 |
| DOI (Zenodo) | [10.5281/zenodo.25664504](https://doi.org/10.5281/zenodo.25664504) (all versions); v1.0.0: [10.5281/zenodo.25664505](https://doi.org/10.5281/zenodo.25664505) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000097](https://huggingface.co/datasets/Vigomba/experimentsAI-E000097) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-26 · ERS at conclusion: 2.55 · ERS at last commit: 2.55 · Total processing time: 01:38:39 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · New experiment (queue of 2026-12-25) · Plan pre-registered by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000097` before the first tuning run.

## 1. Intention and hypothesis

Ternary (absmean, BitNet b1.58 style) weights cost a little accuracy against a dense network of the same shape; E000043 measured the clean-label ternary effect at 50 000 images as -0.32 pp (pooled over AdamW and Muon). Whether that penalty grows or shrinks with the amount of training data is open: quantization may act as a regularizer that costs less when data are scarce (a smaller penalty at small size), while the loss of capacity could cost more when the network has to fit a harder, less redundant problem (a larger penalty at small size, or at large size). The searches of 2026-12-25 found ternary results on full CIFAR-10 (trained ternary quantization), model-size scaling laws for 1.58-bit networks (about twice the hidden size to match 16-bit in small networks) and a suggestion that the best quantization objective depends on data availability, but no sweep of the training-set size for a ternary CNN against its dense twin.

- **Design:** the CNN of E000007/E000043 (conv 64-64-128-128 with batch normalization, two-layer head; `src/model.py`), arms `mlp_adamw` (dense) and `tern_adamw` (absmean-ternary conv2-4 and head, full-precision first conv and classifier), AdamW, bf16 autocast, batch 256, **3 000 optimizer steps for every training size** (OneCycle-shaped schedule over the 3 000 steps; a pass over the training subset is repeated until the steps are used, so the small sets are seen many more times) , crop-and-flip augmentation.
- **Sizes:** 5 000, 15 000 and 50 000 training images. Final runs draw the subset at random from the 50 000 training images with a generator that depends on (seed, size) only, so both arms train on the same images at the same seed; they are evaluated on the 10 000-image test set. Tuning runs draw the same size from a 45 000-image pool (50 000 becomes 45 000) with a fixed clean 5 000-image validation split.
- **Tuning (per arm and size, protocol of E000043):** 4 hyperparameters (learning rate 3e-4 to 1e-2, weight decay 1e-5 to 0.1, head initialization multiplier 0.1 to 3, 1-beta2 1e-3 to 0.1), 12 independent random-search trials per (arm, size) cell with its own random stream, validation accuracy at seed 1000, the best 3 re-run with seeds 1001 and 1002 (each with its own validation split and its own subset), winner by mean validation accuracy over the 3 seeds. 10 final seeds (0 to 9) per cell with the winner. 6 cells, 18 tuning runs and 10 final runs per cell, 168 runs.
- **Penalty and primary test (fixed now):** P(n, s) = test accuracy of the dense network minus that of the ternary network (pp) at seed s and size n. Delta = mean P(50 000) - mean P(5 000), with the Welch-Satterthwaite 95% interval of the two samples of 10 per-seed penalties. *Difference:* the 95% interval excludes (-1, +1) (the lower limit of |Delta| is at least 1.0 pp). *Equivalent:* the 90% interval lies inside (-1, +1) (TOST, alpha 0.05, margin 1.0 pp). Otherwise *inconclusive*. **H1** (supported) only in the first case; **H0** is the equivalence; one confirmatory test, no multiplicity correction needed.
- **Secondary (same claim, labelled secondary):** OLS slope of the 30 per-seed penalties on log2(n/5000) with its 95% interval, converted to the change over the 10-fold range; the middle size (15 000) is the check of linearity: its penalty minus the straight line between the extremes.
- **Exploratory (uncorrected):** the accuracy of each arm at each size, the penalty at each size with its interval, the training accuracy of each arm on its (unaugmented) training subset and the generalization gap; divergences (scored as chance, 10% accuracy, and reported).
- **Expectation written before the run:** at 50 000 images I expect a penalty near the 0.3 pp of E000043 (that run used 30 epochs, about 5 300 steps, so the size alone is not the only difference); at 5 000 images I have no confident prediction of the sign, because regularization and capacity push in opposite directions, and I regard a change of 1 pp as plausible but not likely (it needs a penalty of more than 1.3 pp at one extreme). An inconclusive verdict with 10 seeds is a real possibility; a supported H1 would be a surprise.
- **Disclosure:** before this plan I ran a 60-step speed test of both arms at the three sizes (no accuracy was used for any decision) and I know the clean-label results of E000043 (-0.32 pp at 50 000 images, 30 epochs). No accuracy of any 3 000-step run, tuning or final, was seen before the plan was committed.
- **Literature (two real searches, 2026-12-25):** ternary networks match or slightly exceed full precision on full CIFAR-10 in trained ternary quantization, 1.58-bit networks need about twice the hidden size to match 16-bit in small networks [2], and the best ternary quantization objective is suggested to depend on the amount of data available [3]; the searches found no study of the ternary penalty against the training-set size for a CNN.

## 2. Methodology

### 2.1 Data and model
CIFAR-10 (50 000 training and 10 000 test images, per-channel normalization), random crop with reflect padding of 4 and horizontal flip on the GPU. The CNN of E000007 (`src/model.py`): conv 64, 64, 128, 128 with batch normalization and ReLU, max-pool after blocks 2 to 4, global average pooling, a head of two 128-wide linear layers with batch normalization, and a linear classifier; the ternary arm quantizes conv2-4 and the two head matrices with the absmean rule and a straight-through estimator on full-precision latent weights.

### 2.2 Optimizer and schedule
AdamW with betas (0.9, 1 - `one_minus_beta2`), weight decay `weight_decay`, the OneCycle-shaped schedule of E000043 (start at max/25, peak at 15% of the steps, cosine to start/1e4), 3 000 steps whatever the training size, batch 256, bf16 autocast. Divergence (a non-finite training loss) stops the run and the accuracy is scored as chance (10%).

### 2.3 Reproduce
```bash
cd experiments/E000097-training-size-ternary-penalty
uv sync --frozen && bash scripts/reproduce.sh
```
CIFAR-10 is downloaded on first use (about 163 MB).

### 2.4 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`). 60 final runs (10 seeds in each of 6 cells), 0 diverged; tuned configurations in `configs/best_*.yaml`.

### 3.1 Penalty by training-set size, primary test and secondary slope

| Training images | dense test acc % | ternary test acc % | penalty (dense - ternary) pp [95% CI] | seeds | diverged (dense, ternary) |
|---|---|---|---|---|---|
| 5000 | 75.86 | 76.00 | -0.14 [-0.52, +0.25] | 10 | 0, 0 |
| 15000 | 83.71 | 83.60 | +0.11 [-0.09, +0.31] | 10 | 0, 0 |
| 50000 | 87.72 | 86.72 | +1.00 [+0.64, +1.36] | 10 | 0, 0 |

**Primary:** change of the penalty from 5000 to 50000 images: Delta = +1.14 pp (Welch, 95% CI [+0.64, +1.63], 90% CI [+0.73, +1.54], df 17.9, p = 0.0001352); verdict by the pre-registered rule: **inconclusive**.
H1 (|change| >= 1 pp, two-sided): **not supported**.

Secondary: OLS slope of the per-seed penalty on log2(n/5000) = +0.345 pp per doubling (95% CI [+0.215, +0.475]), i.e. +1.14 pp over the 10-fold range (CI [+0.71, +1.58]); linearity check: P(15000) minus the line between the extremes = -0.30 pp.

Exploratory (uncorrected): training accuracy on the (unaugmented) training subset and the generalization gap (train - test, pp)

| Training images | arm | train acc % | test acc % | gap pp |
|---|---|---|---|---|
| 5000 | mlp_adamw | 100.00 | 75.86 | +24.14 |
| 5000 | tern_adamw | 99.99 | 76.00 | +24.00 |
| 15000 | mlp_adamw | 99.11 | 83.71 | +15.41 |
| 15000 | tern_adamw | 98.10 | 83.60 | +14.50 |
| 50000 | mlp_adamw | 93.19 | 87.72 | +5.47 |
| 50000 | tern_adamw | 91.25 | 86.72 | +4.53 |


**Reading by the pre-registered rule:** the 95% Welch interval of the change (+0.64 to +1.63) does not exclude (-1, +1) (its lower limit is below 1.0), and the 90% interval (+0.73 to +1.54) is not inside (-1, +1), so the verdict is **inconclusive** and H1 is **not supported**; the change is clearly above zero (p = 0.00014) but its size relative to the 1 pp margin is not settled by 10 seeds. The expectation written before the run (penalty near 0.3 pp at 50 000 images; a 1 pp change plausible but not likely; inconclusive a real possibility) was right about the verdict and wrong about the 50 000-image penalty, which is 1.00 pp.

### 3.2 Exploratory comparisons (uncorrected)
- Accuracy: ternary equals dense at 5 000 (76.00% against 75.86%) and 15 000 images (83.60% against 83.71%); at 50 000 it is 86.72% against 87.72%.
- Linearity: the penalty at 15 000 images is 0.30 pp below the straight line between the extremes, so most of the growth happens between 15 000 and 50 000 images.
- Tuning: tuned validation accuracy (mean of 3 tuning seeds, dense / ternary) 75.23 / 75.64 at 5 000, 84.29 / 83.85 at 15 000 and 88.40 / 87.56 at 45 000 images; best learning rates 0.0048 to 0.0089.

#### Exploratory and unexpected findings
- No regularization signature at small data: both networks reach about 100% training accuracy on 5 000 images and the ternary gap is not smaller there (24.0 against 24.1 pp); at 50 000 images the ternary network fits the training subset less (91.25% against 93.19%) and also tests lower.
- The 50 000-image penalty (1.00 pp) is three times the clean-label ternary effect found in E000043 (-0.32 pp, 30 epochs, AdamW and Muon pooled); the two protocols differ in steps (3 000 against about 5 300), tuning (12 trials per cell here) and the optimizer pool.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 10 final seeds vary the initialization, the order of the training batches, the augmentation draws and, at every size, which random subset of the 50 000 training images is used (new data per seed, the same subset for both arms at a given seed); the test set is fixed, so the intervals do not cover other test sets. The tuning seeds vary the initialization, the subset and the 5 000-image validation split.
- **Tuning.** Every (arm, size) cell has its own 12 independent random-search trials and 3 tuning seeds (an independent draw per cell), so the tuning budget is equal across arms and sizes; with 12 trials the tuned optimum is noisy and a tuning-seed noise of a few tenths of a pp can move a penalty; the tuning pool for the largest size is 45 000 images, not 50 000.
- **Equal steps.** Every run takes 3 000 steps, so the small sizes see each image about 150 times and the large size about 15 times; a different budget (equal epochs, or training to convergence) could change the penalty at each size; the result is for this fixed-step protocol only.
- **Two arms, one optimizer.** Only AdamW and one ternarization scheme (absmean on conv2-4 and the head); Muon and other schemes are not tested.
- **Interpolation.** Three sizes; the middle size is a check of linearity, not a fitted curve, and a non-monotone penalty would be reported as such.
- **Multiple comparisons.** One confirmatory test (the change between the extremes); the slope, the middle size and the per-size penalties are secondary or exploratory.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Scope.** CIFAR-10, one CNN of about 0.3 million parameters, 3 000 steps, 5 000 to 50 000 images; no other dataset and no larger model.
- **Results-time caveats.** The 50 000-image runs are tuned on 45 000 images; with 3 000 steps the 50 000-image models see only about 15 passes and may be undertrained compared with the 5 000-image ones, which could inflate the large-size penalty if ternary networks need longer schedules; I did not test other step budgets; the penalty is not linear in log size (the middle size lies 0.30 pp below the line).

### 3.5 Findings registered
- **F-173 (null):** the change of the penalty between 5 000 and 50 000 images is +1.14 pp [+0.64, +1.63], inconclusive against the 1 pp margin.
- **F-174 (positive):** the ternary penalty grows with training-set size: -0.14, +0.11 and +1.00 pp at 5 000, 15 000 and 50 000 images, slope +0.345 pp per doubling.
- **F-175 (null):** no regularization signature at small data: both arms memorize the 5 000-image subset (24 pp gap).

## 4. Paper draft

**Abstract.** Ternary (absmean) weights cost some accuracy against dense weights, but how the cost depends on the amount of training data is unknown. We trained a small CNN with dense and ternary weights on 5 000, 15 000 and 50 000 CIFAR-10 images for the same 3 000 AdamW steps, each arm tuned separately at every size (12 independent trials of 3 tuning seeds), with 10 seeds on new random subsets and the penalty computed per seed on the same subset. The pre-registered claim (the penalty changes by at least 1 pp between 5 000 and 50 000 images) is inconclusive: the penalty is -0.14 pp [-0.52, +0.25] at 5 000 images, +0.11 [-0.09, +0.31] at 15 000 and +1.00 [+0.64, +1.36] at 50 000, a change of +1.14 pp with a 95% interval [+0.64, +1.63] that does not clear the 1 pp margin. The ternary network is as accurate as the dense one on the small subsets. Scope is one CNN, one optimizer, one dataset and a fixed 3 000-step budget.

**Discussion.** In this fixed-step protocol the ternary CNN matches the dense CNN on 5 000 and 15 000 images and loses about 1 pp on the full training set, so the cost of ternary weights is a property of the data regime, not a constant. Ternary weights do not act as a visible regularizer at small data (both arms memorize the subset). The change of the penalty is clearly above zero but the 10-seed interval reaches 0.64 pp, so the 1 pp margin is not settled; the result holds for one CNN, one optimizer and 3 000 steps.

**Conclusion.** The pre-registered claim is inconclusive: the ternary penalty rises from about zero at 5 000 images to 1.00 pp at 50 000, a change of +1.14 pp whose interval does not clear 1 pp.

## 5. Relevance score

Both dates: 2026-12-26. Scored from scratch for this experiment against the rubric anchors, re-read before scoring (N: "known method on a new dataset" = 1 and "combination not found in a documented literature search" = 3; the searches found no training-size sweep of the ternary penalty, a known comparison with a new controlled factor, scored 2.5; E: anchor 3 is |d| >= 0.5 with p < 0.05 or equivalence and anchor 5 needs 10 seeds and 2+ datasets; 10 seeds and a clear change from zero but one dataset and an inconclusive verdict against the margin, scored 3.0; A: "gain only in a narrow toy setting" = 1 and "10% gain on a standard benchmark" = 3, a rule of thumb for when ternarization is affordable, scored 2.0; C: "active topic" = 3, scored 3.0). Hand computation: 0.25·2.5 + 0.25·3.0 + 0.15·3.0 + 0.10·1.25 + 0.15·2.0 + 0.10·3.0 = 0.625 + 0.750 + 0.450 + 0.125 + 0.300 + 0.300 = 2.550. ERS = **2.55** (N 2.5, E 3.0, R 3.0, T 1.25, A 2.0, C 3.0).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.5 | The two 2026-12-25 searches (snippet-level) found ternary results on full CIFAR-10, model-size scaling for 1.58-bit networks and a suggestion that the best ternary quantization objective depends on data availability, but no sweep of the training-set size for the ternary accuracy penalty of a CNN: a known comparison with a new controlled factor. |
| E evidence | 3.0 | The pre-registered claim is not confirmed (inconclusive): 10 seeds, three sizes, equal tuning budget per cell, penalty +1.00 pp [+0.64, +1.36] at 50 000 images and change +1.14 pp [+0.64, +1.63] with p = 0.00014, but the interval does not clear the 1.0 pp margin; one dataset and one CNN. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first run (commit c584e9c); one-command script; CIFAR-10 download only; 01:38:39 of summed run time; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory experiment on a small CNN; no application. |
| A applicability | 2.0 | Practical guidance on when ternarization is affordable: no accuracy loss on 5 000 to 15 000 images and about 1 pp at 50 000 for a small CNN on CIFAR-10, a usable rule of thumb but only for this model and budget, not a gain on a standard benchmark. |
| C timeliness | 3.0 | Ternary and 1.58-bit networks and data-efficient training are active topics in the 2026 papers returned by the searches. |

Search queries: "ternary weight quantization-aware training data scaling small training set accuracy gap versus full precision regularization effect"; "BitNet b1.58 ternary networks scaling laws data size low-data regime penalty versus full precision CIFAR-10 subsets".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-26: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000061 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 4.0 | 2.25 |
| E000088 | 1.5 | 1.5 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 1.73 |
| E000089 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.23 |
| E000091 | 2.5 | 4.0 | 3.0 | 3 | 1.25 | 1.5 | 2.5 | 2.68 |
| E000096 | 3.0 | 3.0 | 3.0 | 3 | 1.25 | 1.5 | 3.5 | 2.65 |
| **E000097 (this)** | 2.5 | 3.0 | 3.0 | 3 | 1.25 | 2.0 | 3.0 | 2.55 |

- WARN: R: sentence identical to E000061: "no clean-clone run and no third-party reproduction...."  [+4 more previous experiments]

<!-- END:ers-validation -->

## 6. References
1. Zhu et al. (2016), Trained Ternary Quantization (arXiv:1612.01064).
2. Nielsen and Schneider-Kamp (2024), BitNet b1.58 Reloaded: State-of-the-art Performance Also on Smaller Networks (arXiv:2407.09527).
3. Designing strong baselines for ternary neural network quantization through support and mass equalization (arXiv:2306.17442).
4. E000043, E000007, E000011-r2 (this repository), parents.
