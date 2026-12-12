package neuron.tree;

/**
 * One node of the decision tree. Internal nodes ask "x[feature] <=
 * threshold?"; leaves carry the majority-class prediction. Every node
 * remembers its training class counts, which is what makes printing,
 * feature importance, and cost-complexity pruning possible after the
 * tree is grown.
 */
public final class Node {
    public final int depth;
    public final int[] classCounts;
    public final int samples;
    public final int prediction;   // majority class (ties: smallest label)
    public final double impurity;

    // Split description; meaningful only when !isLeaf().
    public int feature = -1;
    public double threshold = Double.NaN;
    public double impurityDecrease = 0.0; // weighted, relative to this node
    public Node left;
    public Node right;

    Node(int depth, int[] classCounts, double impurity) {
        this.depth = depth;
        this.classCounts = classCounts.clone();
        this.samples = Impurity.total(classCounts);
        this.impurity = impurity;
        int best = 0;
        for (int c = 1; c < classCounts.length; c++) {
            if (classCounts[c] > classCounts[best]) best = c;
        }
        this.prediction = best;
    }

    public boolean isLeaf() {
        return left == null && right == null;
    }

    /** Training errors if this node were (or is) a leaf. */
    public int leafErrors() {
        return samples - classCounts[prediction];
    }

    public int countLeaves() {
        return isLeaf() ? 1 : left.countLeaves() + right.countLeaves();
    }

    public int countNodes() {
        return isLeaf() ? 1 : 1 + left.countNodes() + right.countNodes();
    }

    public int maxDepth() {
        return isLeaf() ? depth : Math.max(left.maxDepth(), right.maxDepth());
    }

    /** Sum of leaf training errors in this subtree. */
    public int subtreeErrors() {
        return isLeaf() ? leafErrors() : left.subtreeErrors() + right.subtreeErrors();
    }

    void makeLeaf() {
        feature = -1;
        threshold = Double.NaN;
        impurityDecrease = 0.0;
        left = null;
        right = null;
    }
}
