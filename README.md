# decision-tree-from-scratch

A CART-style binary decision tree classifier implemented from first
principles in plain Java — **zero dependencies**, no ML library, no
build tool. Gini/entropy impurity, exhaustive threshold search,
pre-pruning limits, cost-complexity post-pruning, feature
importances, and tree printing are all written by hand and checked
against hand-computed values.

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

## Background / theory

A decision tree classifies by asking a sequence of axis-aligned
yes/no questions — `x_j <= t?` — partitioning the feature space into
rectangles, each leaf predicting its majority class. CART
(Breiman et al., 1984) grows the tree greedily: at every node it
tries **every feature and every midpoint between consecutive
distinct sorted values** as a threshold, and keeps the split with
the largest weighted impurity decrease:

```
decrease = I(parent) - (nL/n)·I(left) - (nR/n)·I(right)

Gini    I = 1 - Σ p_k²            (CART default)
Entropy I = -Σ p_k·log2(p_k)      (ID3/C4.5; 0·log 0 = 0)
```

where `p_k` are the class proportions in a node. Both measures are
0 for a pure node and maximal for an even mix (Gini 0.5, entropy
1 bit, for two classes). In practice the two criteria usually pick
very similar trees — the demo below shows both.

Left unchecked, a tree keeps splitting until leaves are pure:
training accuracy reaches 100% by memorizing noise, while test
accuracy falls. Two families of controls fight that:

- **Pre-pruning** — stop early: `maxDepth`, `minSamplesSplit`,
  `minSamplesLeaf`, `minImpurityDecrease`.
- **Post-pruning** — grow, then cut back. This repo implements a
  simplified **cost-complexity pruning**: bottom-up, a subtree is
  collapsed into a leaf when
  `leafErrorRate + α ≤ subtreeErrorRate + α·leaves`, i.e. when its
  extra leaves don't reduce training error enough to pay α each.
  That is CART's `R_α(T) = R(T) + α·|leaves|` objective applied in
  one bottom-up pass, rather than via the full weakest-link
  sequence of nested subtrees (see Limitations).

**Feature importance** is the total weighted impurity decrease from
splits on each feature (weighted by the node's share of training
samples, so root splits count most), normalized to sum to 1.

Sources are in [`docs/RESEARCH.md`](docs/RESEARCH.md).

## What's inside

- `Impurity` — Gini and entropy from their definitions
- `DecisionTreeClassifier` — greedy CART growth over continuous
  thresholds, builder-style hyperparameters, deterministic
  tie-breaking (lowest feature, then lowest threshold; a split must
  strictly beat the incumbent), simplified cost-complexity pruning,
  feature importances, indented `printTree`
- `Dataset` — seeded synthetic blobs (with a pure-noise feature),
  CSV loading (header + integer label in the last column),
  shuffled train/test split
- `Metrics` — accuracy, confusion matrix
- `Main` — demo CLI (synthetic data, or a CSV path argument)
- 39 hand-checked tests with a plain `main()` runner — no JUnit

## How to run

Requires only a JDK (javac + java on `PATH`; developed and verified
with OpenJDK 17). No Maven/Gradle, nothing to download.

```sh
./run_tests.sh                       # 39 tests
./run_demo.sh                        # synthetic-data demo
./run_demo.sh examples/sample.csv    # fit the sample CSV instead
```

## Example output (real run)

Captured from an actual run; full transcript in
[`examples/output.txt`](examples/output.txt). Data: two overlapping
Gaussian blobs (centers x1 = −1 / +1, unit spread) plus a pure-noise
feature, seed 42, train 225 / test 75. The classes overlap heavily,
so accuracies in the 0.69–0.76 range are what this data supports —
the point is the comparison between tree sizes, not a high score.

```
gini maxDepth=3 minSamplesLeaf=5: leaves=7 depth=3 trainAcc=0.8622 testAcc=0.7200
test confusion matrix (rows=true, cols=pred):
  [28, 12]
  [9, 26]
if x1 <= 0.4261  (n=225, counts=[110, 115], gini=0.4998, decrease=0.2370)
  if x1 <= -0.4027  (n=140, counts=[106, 34], gini=0.3678, decrease=0.0867)
    ...
else
  ...
      predict 1  (n=60, counts=[0, 60], gini=0.0000)

feature importances:
  x1     0.9457
  x2     0.0000
  noise  0.0543

entropy maxDepth=3 minSamplesLeaf=5: leaves=7 depth=3 trainAcc=0.8311 testAcc=0.7600
gini unpruned (full depth): leaves=33 depth=9 trainAcc=1.0000 testAcc=0.6933

cost-complexity pruning sweep (alpha = price per leaf):
  alpha=0.000 leaves=33  depth=9   trainAcc=1.0000 testAcc=0.6933
  alpha=0.001 leaves=33  depth=9   trainAcc=1.0000 testAcc=0.6933
  alpha=0.003 leaves=24  depth=9   trainAcc=0.9778 testAcc=0.6933
  alpha=0.010 leaves=7   depth=6   trainAcc=0.8978 testAcc=0.7333
  alpha=0.030 leaves=2   depth=1   trainAcc=0.8311 testAcc=0.7600
  alpha=0.100 leaves=2   depth=1   trainAcc=0.8311 testAcc=0.7600
```

Reading it honestly:

- The **unpruned tree memorizes** (train 1.0000, 33 leaves) and
  generalizes worst (test 0.6933). Pruning to a 2-leaf stump
  (α ≥ 0.03) gives the best test accuracy here (0.7600) — on this
  data almost all the signal is the first `x1` split.
- **Importance finds the signal**: `x1` gets 0.9457. But the noise
  feature still earns 0.0543 — in the overlap region the depth-3
  tree splits on noise twice, fitting chance patterns. Importance
  measures what the tree used, not what is truly predictive.
- Gini vs entropy at the same limits: 0.7200 vs 0.7600 test — a
  3-sample difference on 75 test points, i.e. noise-level, matching
  the usual "criterion choice rarely matters much" finding.

The sample CSV (12 rows, temperature/humidity) is linearly
separable by temperature; the fitted tree is a single split at
25.0 with train accuracy 1.0000 (see `examples/output.txt`).

## Project structure

```
src/main/java/neuron/tree/Impurity.java               Gini / entropy
src/main/java/neuron/tree/Node.java                   tree node + subtree stats
src/main/java/neuron/tree/DecisionTreeClassifier.java CART growth, pruning, importance, print
src/main/java/neuron/tree/Dataset.java                synthetic blobs, CSV, split
src/main/java/neuron/tree/Metrics.java                accuracy, confusion matrix
src/main/java/neuron/tree/Main.java                   demo CLI
src/test/java/neuron/tree/DecisionTreeTest.java       39 hand-checked tests (plain main)
run_tests.sh / run_demo.sh                            javac + java, no build tool
examples/                                             sample.csv, captured output.txt
docs/RESEARCH.md                                      sources and what was taken from each
```

## Design decisions

- **Exhaustive threshold search.** Every midpoint between distinct
  sorted values is scored; no binning or approximation. Cost is
  `O(depth · features · n log n)`-ish, fine for lab-scale data.
- **Deterministic tie-breaking.** Equal decreases resolve to the
  lowest feature index, then lowest threshold, so the same data
  always grows the same tree.
- **Labels are `int >= 0`**; majority ties in a leaf go to the
  smallest label.
- **No build tool.** `javac` + `java` only, so the repo runs
  anywhere a JDK exists. The test runner is a plain `main()` with
  explicit checks and a non-zero exit on failure.
- **Simplified pruning, stated plainly.** One bottom-up pass over
  the `R_α` objective instead of CART's weakest-link α sequence;
  α is chosen by the user (the demo sweeps it), not by internal
  cross-validation.

## Limitations

- Classification only — no regression trees (variance impurity),
  no categorical splits, no missing-value handling, no class weights.
- Axis-aligned splits only; a diagonal boundary needs a staircase
  of splits.
- Single tree: high variance by nature. Ensembles (bagging,
  random forests, boosting) are the standard fix and are out of
  scope here.
- Pruning is the simplified one-pass variant described above; it
  can keep a subtree that full weakest-link pruning would cut at
  the same α, and vice versa.
- Synthetic demo data only; the accuracies above describe that
  seeded dataset, not any real-world task.

## License

MIT — see [LICENSE](LICENSE).
