package neuron.tree;

/**
 * Hand-checked tests with a plain main() runner -- no JUnit, no build
 * tool, just javac + java (see run_tests.sh). Each check prints one
 * line; any failure exits non-zero.
 */
public final class DecisionTreeTest {

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) {
        testImpurityHandChecked();
        testPerfectSplitOnSeparableData();
        testPureNodeIsLeaf();
        testMaxDepthAndMinSamples();
        testEntropyCriterionAlsoSeparates();
        testFeatureImportanceNoiseFeature();
        testPruningShrinksTree();
        testCsvLoadingAndMetrics();
        testValidationErrors();
        System.out.printf("%n%d passed, %d failed%n", passed, failed);
        if (failed > 0) System.exit(1);
    }

    private static void testImpurityHandChecked() {
        // Pure node: both measures are 0.
        checkClose("gini pure [5,0] = 0", Impurity.gini(new int[] {5, 0}), 0.0);
        checkClose("entropy pure [5,0] = 0", Impurity.entropy(new int[] {5, 0}), 0.0);
        // Even split [5,5]: gini = 1 - 0.25 - 0.25 = 0.5; entropy = 1 bit.
        checkClose("gini even [5,5] = 0.5", Impurity.gini(new int[] {5, 5}), 0.5);
        checkClose("entropy even [5,5] = 1", Impurity.entropy(new int[] {5, 5}), 1.0);
        // [3,1]: gini = 1 - 9/16 - 1/16 = 0.375.
        checkClose("gini [3,1] = 0.375", Impurity.gini(new int[] {3, 1}), 0.375);
        // [3,1]: entropy = -(0.75*log2 0.75 + 0.25*log2 0.25) = 0.811278...
        checkClose("entropy [3,1] = 0.811278", Impurity.entropy(new int[] {3, 1}), 0.8112781244591328);
        // Three even classes: gini = 1 - 3*(1/9) = 2/3; entropy = log2(3).
        checkClose("gini [2,2,2] = 2/3", Impurity.gini(new int[] {2, 2, 2}), 2.0 / 3.0);
        checkClose("entropy [2,2,2] = log2(3)", Impurity.entropy(new int[] {2, 2, 2}),
                Math.log(3) / Math.log(2));
    }

    private static void testPerfectSplitOnSeparableData() {
        // x <= 2.5 separates the classes perfectly; feature 1 is noise.
        double[][] X = {
            {0, 5}, {1, 1}, {2, 9},
            {3, 2}, {4, 8}, {5, 0},
        };
        int[] y = {0, 0, 0, 1, 1, 1};
        DecisionTreeClassifier tree = new DecisionTreeClassifier.Builder().build().fit(X, y);
        check("separable: root splits on feature 0", tree.root().feature == 0);
        checkClose("separable: threshold = 2.5", tree.root().threshold, 2.5);
        check("separable: 2 leaves", tree.root().countLeaves() == 2);
        check("separable: leaves are pure",
                tree.root().left.impurity == 0.0 && tree.root().right.impurity == 0.0);
        checkClose("separable: train accuracy = 1",
                Metrics.accuracy(y, tree.predict(X)), 1.0);
        check("separable: predict left/right",
                tree.predict(new double[] {1.5, 100}) == 0
                        && tree.predict(new double[] {4.5, -100}) == 1);
        double[] imp = tree.featureImportances();
        checkClose("separable: importance feature0 = 1", imp[0], 1.0);
        checkClose("separable: importance noise = 0", imp[1], 0.0);
    }

    private static void testPureNodeIsLeaf() {
        double[][] X = {{0}, {1}, {2}};
        int[] y = {1, 1, 1};
        DecisionTreeClassifier tree = new DecisionTreeClassifier.Builder().build().fit(X, y);
        check("pure data: single leaf", tree.root().isLeaf());
        check("pure data: predicts the only class", tree.predict(new double[] {99}) == 1);
    }

    private static void testMaxDepthAndMinSamples() {
        Dataset data = Dataset.makeBlobs(60, 42L);
        DecisionTreeClassifier stump = new DecisionTreeClassifier.Builder()
                .maxDepth(1).build().fit(data.X, data.y);
        check("maxDepth=1: depth is 1", stump.root().maxDepth() == 1);
        check("maxDepth=1: at most 2 leaves", stump.root().countLeaves() <= 2);

        DecisionTreeClassifier leafy = new DecisionTreeClassifier.Builder()
                .minSamplesLeaf(20).build().fit(data.X, data.y);
        check("minSamplesLeaf=20: every leaf has >= 20 samples",
                minLeafSamples(leafy.root()) >= 20);

        DecisionTreeClassifier noSplit = new DecisionTreeClassifier.Builder()
                .minSamplesSplit(1000).build().fit(data.X, data.y);
        check("minSamplesSplit > n: single leaf", noSplit.root().isLeaf());
    }

    private static int minLeafSamples(Node node) {
        if (node.isLeaf()) return node.samples;
        return Math.min(minLeafSamples(node.left), minLeafSamples(node.right));
    }

    private static void testEntropyCriterionAlsoSeparates() {
        double[][] X = {{0}, {1}, {10}, {11}};
        int[] y = {0, 0, 1, 1};
        DecisionTreeClassifier tree = new DecisionTreeClassifier.Builder()
                .criterion(Impurity.Criterion.ENTROPY).build().fit(X, y);
        checkClose("entropy: threshold = 5.5", tree.root().threshold, 5.5);
        checkClose("entropy: train accuracy = 1",
                Metrics.accuracy(y, tree.predict(X)), 1.0);
    }

    private static void testFeatureImportanceNoiseFeature() {
        Dataset data = Dataset.makeBlobs(150, 42L);
        Dataset[] split = data.trainTestSplit(0.25, 123L);
        DecisionTreeClassifier tree = new DecisionTreeClassifier.Builder()
                .maxDepth(3).minSamplesLeaf(5).build().fit(split[0].X, split[0].y);
        double[] imp = tree.featureImportances();
        double sum = imp[0] + imp[1] + imp[2];
        checkClose("importances sum to 1", sum, 1.0);
        check("signal feature x1 dominates noise feature", imp[0] > imp[2]);
        check("x1 is the most important feature", imp[0] > imp[1] && imp[0] > imp[2]);
    }

    private static void testPruningShrinksTree() {
        Dataset data = Dataset.makeBlobs(150, 42L);
        Dataset[] split = data.trainTestSplit(0.25, 123L);
        DecisionTreeClassifier full = new DecisionTreeClassifier.Builder()
                .build().fit(split[0].X, split[0].y);
        DecisionTreeClassifier pruned = new DecisionTreeClassifier.Builder()
                .ccpAlpha(0.01).build().fit(split[0].X, split[0].y);
        DecisionTreeClassifier stump = new DecisionTreeClassifier.Builder()
                .ccpAlpha(1.0).build().fit(split[0].X, split[0].y);
        check("pruning: alpha=0.01 has fewer leaves than full tree",
                pruned.root().countLeaves() < full.root().countLeaves());
        check("pruning: huge alpha collapses to one leaf", stump.root().isLeaf());
        check("pruning: pruned train accuracy <= full train accuracy",
                Metrics.accuracy(split[0].y, pruned.predict(split[0].X))
                        <= Metrics.accuracy(split[0].y, full.predict(split[0].X)) + 1e-12);
    }

    private static void testCsvLoadingAndMetrics() {
        try {
            Dataset data = Dataset.loadCsv(java.nio.file.Path.of("examples/sample.csv"));
            check("csv: 12 rows loaded", data.X.length == 12);
            check("csv: feature names", data.featureNames.length == 2
                    && data.featureNames[0].equals("temperature"));
            DecisionTreeClassifier tree = new DecisionTreeClassifier.Builder()
                    .maxDepth(4).build().fit(data.X, data.y);
            check("csv: tree fits sample data well",
                    Metrics.accuracy(data.y, tree.predict(data.X)) >= 0.9);
        } catch (Exception e) {
            check("csv: loading threw " + e, false);
        }
        // Hand-checked confusion: tp=2, fp=1, fn=1, tn=1 -> acc 3/5.
        int[] yTrue = {0, 0, 1, 1, 1};
        int[] yPred = {0, 1, 1, 1, 0};
        int[][] cm = Metrics.confusionMatrix(yTrue, yPred, 2);
        check("confusion matrix hand-checked",
                cm[0][0] == 1 && cm[0][1] == 1 && cm[1][0] == 1 && cm[1][1] == 2);
        checkClose("accuracy hand-checked = 0.6", Metrics.accuracy(yTrue, yPred), 0.6);
    }

    private static void testValidationErrors() {
        checkThrows("negative label rejected", () ->
                new DecisionTreeClassifier.Builder().build()
                        .fit(new double[][] {{0}, {1}}, new int[] {0, -1}));
        checkThrows("ragged X rejected", () ->
                new DecisionTreeClassifier.Builder().build()
                        .fit(new double[][] {{0, 1}, {1}}, new int[] {0, 1}));
        checkThrows("predict before fit rejected", () ->
                new DecisionTreeClassifier.Builder().build().predict(new double[] {0}));
        checkThrows("negative ccpAlpha rejected", () ->
                new DecisionTreeClassifier.Builder().ccpAlpha(-0.1).build());
    }

    private static void check(String name, boolean ok) {
        if (ok) { passed++; System.out.println("PASS " + name); }
        else { failed++; System.out.println("FAIL " + name); }
    }

    private static void checkClose(String name, double actual, double expected) {
        boolean ok = Math.abs(actual - expected) < 1e-9;
        if (!ok) name += " (expected " + expected + ", got " + actual + ")";
        check(name, ok);
    }

    private static void checkThrows(String name, Runnable r) {
        try {
            r.run();
            check(name + " (nothing thrown)", false);
        } catch (RuntimeException e) {
            check(name, true);
        }
    }
}
