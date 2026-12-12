# Research notes

Sources actually consulted for this implementation, and what was
taken from each. URLs are the ones returned by web search during
development; nothing here is cited from memory alone, and no DOI is
given where the source page did not provide one.

## Breiman et al. (1984) — CART

- "Decision Trees (CART) and Random Forests", ML from Scratch —
  CART (Breiman et al., 1984) grows greedily one best split at a
  time; Gini/entropy definitions; impurity decrease
  `ΔI = I(parent) − (nL/n)I(L) − (nR/n)I(R)`; trying midpoints
  between sorted distinct values; pre-pruning vs cost-complexity
  pruning `error + α·|leaves|`; worked Gini example (5/5 split into
  4-1 / 1-4 gives decrease 0.18):
  https://officialbhattacharya.github.io/blog/MLFromScratch/01-cart-random-forests.html
- "Decision trees: CART from scratch", Oryon Technology — binary
  axis-aligned questions `x_j ≤ t`, leaf constants, impurity
  measures including `0 log 0 = 0`, at most `n_t − 1` distinct
  splits per feature:
  https://learn.oryontechnology.com/en/m11-ml-supervisado/14-arboles-decision/
- "Decision Trees: Recursive Partitioning", Chris Wirz — CART vs
  ID3/C4.5 (Quinlan) impurity choices, cost-complexity pruning
  `R_α(T) = R(T) + α|T̃|` with α chosen by cross-validation,
  overfitting of deep trees:
  https://www.chriswirz.com/engineering/decision-trees/index.html
- "CART Trees: Classification and Regression Trees", Diego
  Villalba — strictly binary splits, greedy local optimization,
  continuous-threshold search, interpretability as IF-THEN rules:
  https://diego-villalba.com/almacenamienes-y-mineria-de-datos/en/unidades/clasificadores/6-1-clasificacion_cart.html

Taken from these: the greedy recursive-partitioning algorithm, both
impurity formulas, midpoint thresholds on continuous features, the
weighted impurity-decrease split criterion, and the
cost-complexity objective. This repo's pruning is a simplified
one-pass bottom-up application of that objective (collapse a
subtree when its leaves don't pay for themselves at price α),
not CART's full weakest-link sequence of nested subtrees — the
simplification is stated in the README and code.

## Feature importance and pruning practice (rpart / scikit-learn)

- "How to Build a Decision Tree in R with rpart", MetricGate —
  rpart as the canonical CART implementation, variable importance
  as the sum of impurity reductions over splits on that variable,
  cost-complexity equation and choosing the complexity parameter:
  https://metricgate.com/blogs/how-to-run-decision-tree-in-r/
- "Post pruning decision trees with cost complexity pruning",
  scikit-learn documentation — `ccp_alpha` semantics (larger α
  prunes more), weakest-link effective alphas, choosing α by
  validation score:
  https://scikit-learn.org/1.10/auto_examples/tree/plot_cost_complexity_pruning.html
- `sklearn.tree.DecisionTreeClassifier` documentation
  (scikit-learn 1.8) — parameter names/defaults compared against
  (`criterion`, `max_depth`, `min_samples_split`,
  `min_samples_leaf`, `min_impurity_decrease`, `ccp_alpha`):
  https://scikit-learn.org/1.8/modules/generated/sklearn.tree.DecisionTreeClassifier.html

Taken from these: the impurity-decrease definition of feature
importance (here additionally weighted by node sample share and
normalized to sum to 1), and parameter naming. Neither rpart nor
scikit-learn is a dependency — this is plain Java with no libraries
at all.

## What is deliberately not from the sources

- Deterministic split tie-breaking (lowest feature, then lowest
  threshold; strict improvement required) is this repo's stated
  choice so results reproduce exactly.
- All numeric results in the README are from running this repo's
  demo on its seeded synthetic data, not from any publication.
