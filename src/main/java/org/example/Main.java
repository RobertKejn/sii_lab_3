package org.example;

import java.io.*;
import java.math.BigDecimal;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;

public class Main {

    public static double[] generateSeries(int length) {
        double[] data = new double[length];

        for (int t = 0; t < length; t++) {
            data[t] = 10
                    + 5 * Math.sin(0.15 * t)
                    + 2 * Math.sin(0.04 * t)
                    + 0.02 * t;
        }

        return data;
    }

    public static void main4(String[] args) throws IOException {
        double[][] data = CsvDataHelper.readCsv(
                "aapl_raw_data.csv",
                new HashSet<>(List.of(0))
        );

        int targetColumn = 4;
        int window = 5;
        int hidden = 60;
        int outputs = 1;

        double testSize = 0.2;
        int epochs = 50;

        BigDecimal threshold = new BigDecimal("0.000001");

        Object[] split = CsvDataHelper.splitData(
                data,
                window,
                targetColumn,
                testSize
        );

        double[][] trainInput = (double[][]) split[0];
        double[][] trainOutput = (double[][]) split[1];

        double[][] testInput = (double[][]) split[2];
        double[][] testOutput = (double[][]) split[3];

        int parameterCount = data[0].length;

        DataNormalizer normalizer = new DataNormalizer(parameterCount);
        normalizer.fit(trainInput, trainOutput);

        trainInput = normalizer.normalizeInputs(trainInput);
        testInput = normalizer.normalizeInputs(testInput);

        trainOutput = normalizer.normalizeTargets(trainOutput);
        testOutput = normalizer.normalizeTargets(testOutput);

        int iters = 25;
        double[][] results = new double[iters][2];

        FuzzyLayer fuzzyLayer = new FuzzyLayer(
                100,
                trainInput[0].length
        );
        fuzzyLayer.loadData(trainInput);
        fuzzyLayer.fit(threshold.doubleValue());

        for (int epo = 10; epo < 10 * iters; epo += 10) {

            System.out.println();
            System.out.println("======================================");
            System.out.println("Training network with " + epo + " clusters");
            System.out.println("======================================");


            NeuralNetwork network = new NeuralNetwork(
                    new int[]{100, 100, outputs},
                    fuzzyLayer
            );

            network.fit(
                    trainInput,
                    trainOutput,
                    epo,
                    1
            );

            double testMse = 0.0;
            for (int i = 0; i < testInput.length; i++) {
                double[] prediction = network.feedForward(testInput[i]);

                double diff = prediction[0] - testOutput[i][0];
                testMse += diff * diff;
            }

            testMse /= testInput.length;

            results[epo/10-1][0] = epo;
            results[epo/10-1][1] = testMse;

            System.out.println();
            System.out.println("Clusters: " + epo);
            System.out.println("Test MSE (normalized): " + testMse);
        }

        System.out.println();
        System.out.println("======================================");
        System.out.println("FINAL RESULTS");
        System.out.println("======================================");

        System.out.printf("%-15s | %-20s%n", "Clusters", "Test MSE");
        System.out.println("--------------------------------------");

        for (double[] result : results) {
            System.out.printf(
                    "%-15.0f | %-20.10f%n",
                    result[0],
                    result[1]
            );
        }
    }

    public static void main(String[] args) throws IOException, ClassNotFoundException {
        double[][] data = CsvDataHelper.readCsv("aapl_raw_data.csv", new HashSet<>(List.of(0)));

        int targetColumn = 4;
        int window = 5;
        int clusters = 200;
        int hidden = 60;
        int outputs = 1;
        double testSize = 0.2;
        int epoch = 50;
        BigDecimal threshold = new BigDecimal("0.000001");

        Object[] split = CsvDataHelper.splitData(data, window, targetColumn, testSize);

        double[][] trainInput = (double[][]) split[0];
        double[][] trainOutput = (double[][]) split[1];

        double[][] testInput = (double[][]) split[2];
        double[][] testOutput = (double[][]) split[3];


        int parameterCount = data[0].length;
        DataNormalizer normalizer = new DataNormalizer(parameterCount);
        normalizer.fit(trainInput, trainOutput);

        trainInput = normalizer.normalizeInputs(trainInput);
        testInput = normalizer.normalizeInputs(testInput);
        trainOutput = normalizer.normalizeTargets(trainOutput);
        testOutput = normalizer.normalizeTargets(testOutput);


        String networkPath = String.format("bad_network_n_w%d_c%d_e%d_h%d_t%d", window, clusters, epoch, hidden, threshold.scale() + 1); //"bad_network_w20_c200_e50_t6";
        NeuralNetwork network;
        boolean saveNetwork = !Files.isRegularFile(Path.of(networkPath));
        if (saveNetwork) {
            FuzzyLayer fuzzyLayer = new FuzzyLayer(clusters, trainInput[0].length);

            fuzzyLayer.loadData(trainInput);
            fuzzyLayer.fit(threshold.doubleValue());

            network = new NeuralNetwork(
                    new int[]{clusters, hidden, outputs},
                    fuzzyLayer
            );
            network.dataNormalizer = normalizer;

            network.fit(
                    trainInput,
                    trainOutput,
                    epoch,
                    1
            );
            saveNetwork(network, networkPath);
        } else network = readNetwork(networkPath);

        normalizer = network.dataNormalizer;
        double[][] results = new double[testInput.length][1];

        for (int i = 0; i < testInput.length; i++) {
            double[] res = network.feedForward(testInput[i]);
            double pred = normalizer.denormalizePrediction(res[0]);
            double reference = normalizer.denormalizePrediction(testOutput[i][0]);
            testOutput[i][0] = reference;
            results[i][0] = pred;
            System.out.println(
                    "Prediction: " + pred +
                            " | Reference: " + reference +
                            " | Diff: " + (reference - pred)
            );
        }

        ErrorChartPanel.show(network.getLearningLog());
        PlotPanel.show(testOutput, results);

    }

    public static void main2(String[] args) throws IOException, ClassNotFoundException {
        int window = 2;
        int clusters = 50;
        int hidden = 100;
        int outputs = 1;
        int samples = 1000;
        double testSize = 0.2;
        int epoch = 50;
        BigDecimal threshold = new BigDecimal("0.000001");

        double[] dataRaw = generateSeries(samples);
        Object[] split = DataSplitHelper.splitDataForSlidingWindowWithPredict(dataRaw, window, 1, testSize);

        double[][] trainInput = (double[][]) split[0];
        double[][] trainOutput = (double[][]) split[1];

        double[][] testInput = (double[][]) split[2];
        double[][] testOutput = (double[][]) split[3];

        int parameterCount = 1;
        DataNormalizer normalizer = new DataNormalizer(parameterCount);
        normalizer.fit(trainInput, trainOutput);

        trainInput = normalizer.normalizeInputs(trainInput);
        testInput = normalizer.normalizeInputs(testInput);
        trainOutput = normalizer.normalizeTargets(trainOutput);
        testOutput = normalizer.normalizeTargets(testOutput);

        String networkPath = String.format("sin_w%d_c%d_e%d_h%d_t%d", window, clusters, epoch, hidden, threshold.scale() + 1);
        NeuralNetwork network;
        boolean saveNetwork = !Files.isRegularFile(Path.of(networkPath));
        if (saveNetwork) {
            FuzzyLayer fuzzyLayer = new FuzzyLayer(clusters, trainInput[0].length);
            fuzzyLayer.loadData(trainInput);
            fuzzyLayer.fit(threshold.doubleValue());

            network = new NeuralNetwork(
                    new int[]{clusters, hidden, outputs},
                    fuzzyLayer
            );

            network.fit(
                    trainInput,
                    trainOutput,
                    epoch,
                    1
            );
            network.dataNormalizer = normalizer;
            saveNetwork(network, networkPath);
        } else network = readNetwork(networkPath);

        normalizer = network.dataNormalizer;

        double[][] results = new double[testInput.length][1];
        for (int i = 0; i < testInput.length; i++) {
            double[] res = network.feedForward(testInput[i]);
            double pred = normalizer.denormalizePrediction(res[0]);
            double reference = normalizer.denormalizePrediction(testOutput[i][0]);
            testOutput[i][0] = reference;
            results[i][0] = pred;
            System.out.println(
                    "Prediction: " + pred +
                            " | Reference: " + reference +
                            " | Diff: " + (reference - pred)
            );
        }
        ErrorChartPanel.show(network.getLearningLog());
        PlotPanel.show(testOutput, results);
    }

    static void saveNetwork(NeuralNetwork network, String path) throws IOException {
        ObjectOutputStream ous = new ObjectOutputStream(new FileOutputStream(path));
        ous.writeObject(network);
        ous.flush();
        ous.close();
    }

    static NeuralNetwork readNetwork(String path) throws IOException, ClassNotFoundException {
        ObjectInputStream ois = new ObjectInputStream(new FileInputStream(path));
        NeuralNetwork neuralNetwork = (NeuralNetwork) ois.readObject();
        ois.close();
        return neuralNetwork;
    }
}




