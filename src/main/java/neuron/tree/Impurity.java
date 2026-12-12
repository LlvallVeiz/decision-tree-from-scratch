package neuron.tree;

/**
 * Node impurity measures for classification, from their definitions.
 *
 * For class proportions p_k in a node:
 *   Gini    = 1 - sum(p_k^2)          (CART's default)
 *   Entropy = -sum(p_k * log2(p_k))    (ID3/C4.5 information gain)
 * Both are 0 for a pure node and maximal for an even class mix.
 * The convention 0 * log2(0) = 0 is used for absent classes.
 */
public final class Impurity {

    public enum Criterion { GINI, ENTROPY }

    private Impurity() {}

    public static double gini(int[] classCounts) {
        int n = total(classCounts);
        if (n == 0) return 0.0;
        double sumSq = 0.0;
        for (int c : classCounts) {
            double p = (double) c / n;
            sumSq += p * p;
        }
        return 1.0 - sumSq;
    }

    public static double entropy(int[] classCounts) {
        int n = total(classCounts);
        if (n == 0) return 0.0;
        double h = 0.0;
        for (int c : classCounts) {
            if (c == 0) continue; // 0 * log2(0) = 0 by convention
            double p = (double) c / n;
            h -= p * (Math.log(p) / Math.log(2.0));
        }
        return h;
    }

    public static double of(Criterion criterion, int[] classCounts) {
        return criterion == Criterion.GINI ? gini(classCounts) : entropy(classCounts);
    }

    static int total(int[] classCounts) {
        int n = 0;
        for (int c : classCounts) n += c;
        return n;
    }
}
