package neuron.tree;

import java.nio.file.Path;

/**
 * Demo: overlapping blobs with a noise feature (seed 42), plus an
 * optional CSV run when a path argument is given.
 *
 *   java -cp out neuron.tree.Main                 synthetic demo
 *   java -cp out neuron.tree.Main examples/sample.csv
 */
public final class Main {

    public static void main(String[] args) throws Exception {
        if (args.length > 0) {
            runCsv(Path.of(args[0]));
            return;
        }
        Dataset data = Dataset.makeBlobs(150, 42L);
        Dataset[] split = data.trainTestSplit(0.25, 123L);
        Dataset train = split[0], test = split[1];
        System.out.println("=== Decision tree (CART) on overlapping blobs ===");
        System.out.printf("train=%d test=%d features=%s (noise = pure noise)%n",
                train.X.length, test.X.length, String.join(", ", data.featureNames));

        DecisionTreeClassifier shallow = new DecisionTreeClassifier.Builder()
                .criterion(Impurity.Criterion.GINI).maxDepth(3).minSamplesLeaf(5)
                .build().fit(train.X, train.y);
        report("gini maxDepth=3 minSamplesLeaf=5", shallow, train, test);
        System.out.println(shallow.printTree(data.featureNames));
        double[] importance = shallow.featureImportances();
        System.out.println("feature importances:");
        for (int i = 0; i < importance.length; i++) {
            System.out.printf("  %-6s %.4f%n", data.featureNames[i], importance[i]);
        }

        DecisionTreeClassifier entropy = new DecisionTreeClassifier.Builder()
                .criterion(Impurity.Criterion.ENTROPY).maxDepth(3).minSamplesLeaf(5)
                .build().fit(train.X, train.y);
        report("entropy maxDepth=3 minSamplesLeaf=5", entropy, train, test);

        DecisionTreeClassifier full = new DecisionTreeClassifier.Builder()
                .criterion(Impurity.Criterion.GINI)
                .build().fit(train.X, train.y);
        report("gini unpruned (full depth)", full, train, test);

        System.out.println("cost-complexity pruning sweep (alpha = price per leaf):");
        for (double alpha : new double[] {0.0, 0.001, 0.003, 0.01, 0.03, 0.1}) {
            DecisionTreeClassifier pruned = new DecisionTreeClassifier.Builder()
                    .criterion(Impurity.Criterion.GINI).ccpAlpha(alpha)
                    .build().fit(train.X, train.y);
            System.out.printf("  alpha=%.3f leaves=%-3d depth=%-3d trainAcc=%.4f testAcc=%.4f%n",
                    alpha, pruned.root().countLeaves(), pruned.root().maxDepth(),
                    Metrics.accuracy(train.y, pruned.predict(train.X)),
                    Metrics.accuracy(test.y, pruned.predict(test.X)));
        }
    }

    private static void runCsv(Path path) throws Exception {
        Dataset data = Dataset.loadCsv(path);
        DecisionTreeClassifier tree = new DecisionTreeClassifier.Builder()
                .criterion(Impurity.Criterion.GINI).maxDepth(4)
                .build().fit(data.X, data.y);
        System.out.println("=== Decision tree on " + path + " ===");
        System.out.printf("rows=%d features=%s%n", data.X.length,
                String.join(", ", data.featureNames));
        System.out.print(tree.printTree(data.featureNames));
        System.out.printf("train accuracy = %.4f%n",
                Metrics.accuracy(data.y, tree.predict(data.X)));
    }

    private static void report(String name, DecisionTreeClassifier tree,
                               Dataset train, Dataset test) {
        int[] testPred = tree.predict(test.X);
        System.out.printf("%n%s: leaves=%d depth=%d trainAcc=%.4f testAcc=%.4f%n",
                name, tree.root().countLeaves(), tree.root().maxDepth(),
                Metrics.accuracy(train.y, tree.predict(train.X)),
                Metrics.accuracy(test.y, testPred));
        System.out.println("test confusion matrix (rows=true, cols=pred):");
        System.out.print(Metrics.formatConfusion(
                Metrics.confusionMatrix(test.y, testPred, tree.nClasses())));
    }
}
