
package org.example;

import java.io.Serializable;

public class DataNormalizer implements Serializable {

    private final int parameterCount;

    private final double[] inputMin;
    private final double[] inputMax;

    private double targetMin;
    private double targetMax;

    private static final double TARGET_LOW = 0.05;
    private static final double TARGET_HIGH = 0.95;

    public DataNormalizer(int parameterCount) {
        this.parameterCount = parameterCount;
        this.inputMin = new double[parameterCount];
        this.inputMax = new double[parameterCount];
    }

    // Вычисляем коэффициенты только по обучающей выборке
    public void fit(double[][] trainInput, double[][] trainOutput) {

        for (int p = 0; p < parameterCount; p++) {
            inputMin[p] = Double.POSITIVE_INFINITY;
            inputMax[p] = Double.NEGATIVE_INFINITY;
        }

        for (double[] row : trainInput) {
            for (int i = 0; i < row.length; i++) {
                int parameter = i % parameterCount;

                inputMin[parameter] =
                        Math.min(inputMin[parameter], row[i]);

                inputMax[parameter] =
                        Math.max(inputMax[parameter], row[i]);
            }
        }

        targetMin = Double.POSITIVE_INFINITY;
        targetMax = Double.NEGATIVE_INFINITY;

        for (double[] row : trainOutput) {
            for (double value : row) {
                targetMin = Math.min(targetMin, value);
                targetMax = Math.max(targetMax, value);
            }
        }
    }

    public double[][] normalizeInputs(double[][] data) {
        double[][] result = new double[data.length][];

        for (int i = 0; i < data.length; i++) {
            result[i] = new double[data[i].length];

            for (int j = 0; j < data[i].length; j++) {
                int parameter = j % parameterCount;

                double range =
                        inputMax[parameter] - inputMin[parameter];

                result[i][j] = range == 0 ? 0.5 :
                        (data[i][j] - inputMin[parameter]) / range;
            }
        }

        return result;
    }

    public double[][] normalizeTargets(double[][] data) {
        double[][] result = new double[data.length][1];

        double range = targetMax - targetMin;

        for (int i = 0; i < data.length; i++) {
            result[i][0] = range == 0 ? 0.5 :
                    TARGET_LOW +
                            (data[i][0] - targetMin) / range *
                                    (TARGET_HIGH - TARGET_LOW);
        }

        return result;
    }

    public double denormalizePrediction(double value) {
        return targetMin +
                (value - TARGET_LOW) /
                        (TARGET_HIGH - TARGET_LOW) *
                        (targetMax - targetMin);
    }

    public double[][] denormalizeTargets(double[][] data) {
        double[][] result = new double[data.length][1];

        for (int i = 0; i < data.length; i++) {
            result[i][0] = denormalizePrediction(data[i][0]);
        }

        return result;
    }
}
