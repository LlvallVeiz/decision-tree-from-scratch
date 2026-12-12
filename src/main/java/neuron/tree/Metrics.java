package neuron.tree;

/** Accuracy and confusion matrix from their definitions. */
public final class Metrics {

    private Metrics() {}

    public static double accuracy(int[] yTrue, int[] yPred) {
        if (yTrue.length == 0 || yTrue.length != yPred.length) {
            throw new IllegalArgumentException("yTrue/yPred must be non-empty and equal length");
        }
        int correct = 0;
        for (int i = 0; i < yTrue.length; i++) {
            if (yTrue[i] == yPred[i]) correct++;
        }
        return (double) correct / yTrue.length;
    }

    /** Rows = true label, columns = predicted label. */
    public static int[][] confusionMatrix(int[] yTrue, int[] yPred, int nClasses) {
        int[][] cm = new int[nClasses][nClasses];
        for (int i = 0; i < yTrue.length; i++) cm[yTrue[i]][yPred[i]]++;
        return cm;
    }

    public static String formatConfusion(int[][] cm) {
        StringBuilder sb = new StringBuilder();
        for (int[] row : cm) {
            sb.append("  [");
            for (int j = 0; j < row.length; j++) {
                if (j > 0) sb.append(", ");
                sb.append(row[j]);
            }
            sb.append("]\n");
        }
        return sb.toString();
    }
}
