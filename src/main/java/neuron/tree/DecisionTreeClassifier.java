package neuron.tree;

import java.util.Arrays;

/**
 * CART-style binary decision tree classifier, from scratch.
 *
 * Growing is greedy recursive partitioning: at each node, every
 * feature is sorted and every midpoint between consecutive distinct
 * values is tried as a threshold; the split with the largest weighted
 * impurity decrease wins. Ties resolve deterministically to the
 * lowest feature index, then the lowest threshold (strict improvement
 * is required to replace the incumbent split).
 *
 * Stopping rules (pre-pruning): maxDepth, minSamplesSplit,
 * minSamplesLeaf, minImpurityDecrease, or a pure node.
 *
 * Post-pruning is a simplified cost-complexity pruning: bottom-up, a
 * subtree is collapsed into a leaf when
 *     leafErrorRate + alpha * 1  <=  subtreeErrorRate + alpha * leaves
 * i.e. when the extra leaves do not buy enough training-error
 * reduction to pay alpha each. This is the R_alpha(T) = R(T) +
 * alpha*|leaves| objective from CART, applied in one bottom-up pass
 * rather than via the full weakest-link alpha sequence (see README).
 */
public final class DecisionTreeClassifier {

    private final Impurity.Criterion criterion;
    private final int maxDepth;          // Integer.MAX_VALUE = unlimited
    private final int minSamplesSplit;
    private final int minSamplesLeaf;
    private final double minImpurityDecrease;
    private final double ccpAlpha;

    private Node root;
    private int nFeatures;
    private int nClasses;
    private int nTrain;

    private DecisionTreeClassifier(Builder b) {
        this.criterion = b.criterion;
        this.maxDepth = b.maxDepth;
        this.minSamplesSplit = b.minSamplesSplit;
        this.minSamplesLeaf = b.minSamplesLeaf;
        this.minImpurityDecrease = b.minImpurityDecrease;
        this.ccpAlpha = b.ccpAlpha;
    }

    public static final class Builder {
        private Impurity.Criterion criterion = Impurity.Criterion.GINI;
        private int maxDepth = Integer.MAX_VALUE;
        private int minSamplesSplit = 2;
        private int minSamplesLeaf = 1;
        private double minImpurityDecrease = 0.0;
        private double ccpAlpha = 0.0;

        public Builder criterion(Impurity.Criterion c) { this.criterion = c; return this; }
        public Builder maxDepth(int d) { this.maxDepth = d; return this; }
        public Builder minSamplesSplit(int n) { this.minSamplesSplit = n; return this; }
        public Builder minSamplesLeaf(int n) { this.minSamplesLeaf = n; return this; }
        public Builder minImpurityDecrease(double v) { this.minImpurityDecrease = v; return this; }
        public Builder ccpAlpha(double a) { this.ccpAlpha = a; return this; }

        public DecisionTreeClassifier build() {
            if (maxDepth < 0) throw new IllegalArgumentException("maxDepth must be >= 0");
            if (minSamplesSplit < 2) throw new IllegalArgumentException("minSamplesSplit must be >= 2");
            if (minSamplesLeaf < 1) throw new IllegalArgumentException("minSamplesLeaf must be >= 1");
            if (minImpurityDecrease < 0) throw new IllegalArgumentException("minImpurityDecrease must be >= 0");
            if (ccpAlpha < 0) throw new IllegalArgumentException("ccpAlpha must be >= 0");
            return new DecisionTreeClassifier(this);
        }
    }

    public DecisionTreeClassifier fit(double[][] X, int[] y) {
        validate(X, y);
        nFeatures = X[0].length;
        nTrain = X.length;
        nClasses = 0;
        for (int label : y) nClasses = Math.max(nClasses, label + 1);
        int[] indices = new int[X.length];
        for (int i = 0; i < indices.length; i++) indices[i] = i;
        root = grow(X, y, indices, 0);
        if (ccpAlpha > 0.0) prune(root);
        return this;
    }

    private void validate(double[][] X, int[] y) {
        if (X == null || y == null || X.length == 0 || X.length != y.length) {
            throw new IllegalArgumentException("X and y must be non-empty and equal length");
        }
        int width = X[0].length;
        if (width == 0) throw new IllegalArgumentException("X must have at least one feature");
        for (int i = 0; i < X.length; i++) {
            if (X[i].length != width) throw new IllegalArgumentException("ragged X at row " + i);
            if (y[i] < 0) throw new IllegalArgumentException("labels must be >= 0, got " + y[i]);
            for (double v : X[i]) {
                if (Double.isNaN(v) || Double.isInfinite(v)) {
                    throw new IllegalArgumentException("features must be finite");
                }
            }
        }
    }

    private Node grow(double[][] X, int[] y, int[] idx, int depth) {
        int[] counts = classCounts(y, idx);
        double impurity = Impurity.of(criterion, counts);
        Node node = new Node(depth, counts, impurity);

        boolean pure = impurity == 0.0;
        if (pure || depth >= maxDepth || idx.length < minSamplesSplit) {
            return node;
        }

        // Search the best (feature, threshold) split.
        int bestFeature = -1;
        double bestThreshold = Double.NaN;
        double bestDecrease = minImpurityDecrease; // must strictly beat this
        int n = idx.length;

        Integer[] sorted = new Integer[n];
        for (int f = 0; f < nFeatures; f++) {
            final int feature = f;
            for (int i = 0; i < n; i++) sorted[i] = idx[i];
            Arrays.sort(sorted, (a, b) -> Double.compare(X[a][feature], X[b][feature]));

            int[] leftCounts = new int[nClasses];
            int[] rightCounts = counts.clone();
            for (int i = 0; i < n - 1; i++) {
                int label = y[sorted[i]];
                leftCounts[label]++;
                rightCounts[label]--;
                double v = X[sorted[i]][feature];
                double next = X[sorted[i + 1]][feature];
                if (v == next) continue; // threshold must separate distinct values
                int nLeft = i + 1;
                int nRight = n - nLeft;
                if (nLeft < minSamplesLeaf || nRight < minSamplesLeaf) continue;
                double weighted = (nLeft * Impurity.of(criterion, leftCounts)
                        + nRight * Impurity.of(criterion, rightCounts)) / n;
                double decrease = impurity - weighted;
                if (decrease > bestDecrease + 1e-12) {
                    bestDecrease = decrease;
                    bestFeature = feature;
                    bestThreshold = (v + next) / 2.0;
                }
            }
        }

        if (bestFeature < 0) return node; // no split beats the threshold

        int leftSize = 0;
        for (int i : idx) if (X[i][bestFeature] <= bestThreshold) leftSize++;
        int[] leftIdx = new int[leftSize];
        int[] rightIdx = new int[n - leftSize];
        int li = 0, ri = 0;
        for (int i : idx) {
            if (X[i][bestFeature] <= bestThreshold) leftIdx[li++] = i;
            else rightIdx[ri++] = i;
        }

        node.feature = bestFeature;
        node.threshold = bestThreshold;
        node.impurityDecrease = bestDecrease;
        node.left = grow(X, y, leftIdx, depth + 1);
        node.right = grow(X, y, rightIdx, depth + 1);
        return node;
    }

    /** Bottom-up cost-complexity pruning; see class doc. */
    private void prune(Node node) {
        if (node.isLeaf()) return;
        prune(node.left);
        prune(node.right);
        double leafCost = (double) node.leafErrors() / nTrain + ccpAlpha;
        double subtreeCost = (double) node.subtreeErrors() / nTrain
                + ccpAlpha * node.countLeaves();
        if (leafCost <= subtreeCost) node.makeLeaf();
    }

    private int[] classCounts(int[] y, int[] idx) {
        int[] counts = new int[nClasses];
        for (int i : idx) counts[y[i]]++;
        return counts;
    }

    public int predict(double[] x) {
        if (root == null) throw new IllegalStateException("model is not fitted yet");
        if (x.length != nFeatures) {
            throw new IllegalArgumentException("expected " + nFeatures + " features, got " + x.length);
        }
        Node node = root;
        while (!node.isLeaf()) {
            node = x[node.feature] <= node.threshold ? node.left : node.right;
        }
        return node.prediction;
    }

    public int[] predict(double[][] X) {
        int[] out = new int[X.length];
        for (int i = 0; i < X.length; i++) out[i] = predict(X[i]);
        return out;
    }

    /**
     * Feature importance: total weighted impurity decrease contributed
     * by splits on each feature, normalized to sum to 1 (all zeros if
     * the tree never split). Weighting by node sample share makes a
     * split near the root count more than a deep one.
     */
    public double[] featureImportances() {
        if (root == null) throw new IllegalStateException("model is not fitted yet");
        double[] importance = new double[nFeatures];
        accumulateImportance(root, importance);
        double total = 0.0;
        for (double v : importance) total += v;
        if (total > 0) {
            for (int i = 0; i < importance.length; i++) importance[i] /= total;
        }
        return importance;
    }

    private void accumulateImportance(Node node, double[] importance) {
        if (node.isLeaf()) return;
        importance[node.feature] += (double) node.samples / nTrain * node.impurityDecrease;
        accumulateImportance(node.left, importance);
        accumulateImportance(node.right, importance);
    }

    public Node root() { return root; }
    public int nClasses() { return nClasses; }

    /** Indented text rendering of the tree. */
    public String printTree(String[] featureNames) {
        if (root == null) throw new IllegalStateException("model is not fitted yet");
        StringBuilder sb = new StringBuilder();
        printNode(root, featureNames, "", sb);
        return sb.toString();
    }

    private void printNode(Node node, String[] names, String indent, StringBuilder sb) {
        String counts = Arrays.toString(node.classCounts);
        if (node.isLeaf()) {
            sb.append(String.format("%spredict %d  (n=%d, counts=%s, %s=%.4f)%n",
                    indent, node.prediction, node.samples, counts,
                    criterion.name().toLowerCase(), node.impurity));
            return;
        }
        String name = names != null && node.feature < names.length
                ? names[node.feature] : "x" + node.feature;
        sb.append(String.format("%sif %s <= %.4f  (n=%d, counts=%s, %s=%.4f, decrease=%.4f)%n",
                indent, name, node.threshold, node.samples, counts,
                criterion.name().toLowerCase(), node.impurity, node.impurityDecrease));
        printNode(node.left, names, indent + "  ", sb);
        sb.append(indent).append("else\n");
        printNode(node.right, names, indent + "  ", sb);
    }
}
