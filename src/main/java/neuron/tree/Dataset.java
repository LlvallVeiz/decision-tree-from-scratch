package neuron.tree;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/** Seeded synthetic data, CSV loading, and a shuffled train/test split. */
public final class Dataset {
    public final double[][] X;
    public final int[] y;
    public final String[] featureNames;

    public Dataset(double[][] X, int[] y, String[] featureNames) {
        this.X = X;
        this.y = y;
        this.featureNames = featureNames;
    }

    /**
     * Two overlapping 2-D Gaussian blobs plus one pure-noise feature.
     * Class 0 centers at (-1, 0), class 1 at (1, 0), unit spread; the
     * third feature is standard normal noise for both classes, so a
     * sane tree should give it near-zero importance. Overlap is
     * deliberate: separable data would let an unpruned tree hit 100%
     * and hide the overfitting/pruning story.
     */
    public static Dataset makeBlobs(int nPerClass, long seed) {
        Random rng = new Random(seed);
        int n = 2 * nPerClass;
        double[][] X = new double[n][3];
        int[] y = new int[n];
        for (int i = 0; i < n; i++) {
            int label = i < nPerClass ? 0 : 1;
            double center = label == 0 ? -1.0 : 1.0;
            X[i][0] = center + rng.nextGaussian();
            X[i][1] = rng.nextGaussian();
            X[i][2] = rng.nextGaussian(); // noise feature
            y[i] = label;
        }
        shuffle(X, y, rng);
        return new Dataset(X, y, new String[] {"x1", "x2", "noise"});
    }

    /** Load a CSV with a header row; last column is the integer label. */
    public static Dataset loadCsv(Path path) throws IOException {
        List<String> lines = Files.readAllLines(path);
        if (lines.size() < 2) throw new IOException("CSV needs a header and at least one row: " + path);
        String[] header = lines.get(0).split(",");
        String[] names = new String[header.length - 1];
        System.arraycopy(header, 0, names, 0, names.length);
        List<double[]> rows = new ArrayList<>();
        List<Integer> labels = new ArrayList<>();
        for (int i = 1; i < lines.size(); i++) {
            String line = lines.get(i).trim();
            if (line.isEmpty()) continue;
            String[] parts = line.split(",");
            if (parts.length != header.length) {
                throw new IOException("row " + (i + 1) + " has " + parts.length
                        + " columns, expected " + header.length);
            }
            double[] row = new double[parts.length - 1];
            for (int j = 0; j < row.length; j++) row[j] = Double.parseDouble(parts[j].trim());
            rows.add(row);
            labels.add(Integer.parseInt(parts[parts.length - 1].trim()));
        }
        int[] y = new int[labels.size()];
        for (int i = 0; i < y.length; i++) y[i] = labels.get(i);
        return new Dataset(rows.toArray(new double[0][]), y, names);
    }

    /** Returns {train, test} after a seeded shuffle. */
    public Dataset[] trainTestSplit(double testFraction, long seed) {
        if (testFraction <= 0 || testFraction >= 1) {
            throw new IllegalArgumentException("testFraction must be in (0, 1)");
        }
        double[][] Xc = new double[X.length][];
        for (int i = 0; i < X.length; i++) Xc[i] = X[i].clone();
        int[] yc = y.clone();
        shuffle(Xc, yc, new Random(seed));
        int nTest = (int) Math.round(X.length * testFraction);
        int nTrain = X.length - nTest;
        double[][] Xtr = new double[nTrain][], Xte = new double[nTest][];
        int[] ytr = new int[nTrain], yte = new int[nTest];
        System.arraycopy(Xc, 0, Xtr, 0, nTrain);
        System.arraycopy(Xc, nTrain, Xte, 0, nTest);
        System.arraycopy(yc, 0, ytr, 0, nTrain);
        System.arraycopy(yc, nTrain, yte, 0, nTest);
        return new Dataset[] {
            new Dataset(Xtr, ytr, featureNames),
            new Dataset(Xte, yte, featureNames)
        };
    }

    private static void shuffle(double[][] X, int[] y, Random rng) {
        for (int i = X.length - 1; i > 0; i--) {
            int j = rng.nextInt(i + 1);
            double[] tmpX = X[i]; X[i] = X[j]; X[j] = tmpX;
            int tmpY = y[i]; y[i] = y[j]; y[j] = tmpY;
        }
    }
}
