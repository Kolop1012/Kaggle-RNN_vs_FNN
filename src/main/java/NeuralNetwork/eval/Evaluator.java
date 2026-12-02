package NeuralNetwork.eval;

import NeuralNetwork.data.Scaler;
import NeuralNetwork.data.Samples;
import NeuralNetwork.model.TrainableNetwork;

import java.util.Locale;

/**
 * Wertet das trainierte Netz aus - Argmax bei One-Hot, Rundung sonst.
 */
public class Evaluator {
    
    private final TrainableNetwork net;
    private final Scaler targetScaler;
    private final boolean oneHot;
    
    public Evaluator(TrainableNetwork net, Scaler targetScaler, boolean oneHot) {
        this.net = net;
        this.targetScaler = targetScaler;
        this.oneHot = oneHot;
    }
    
    public EvalResult evaluate(double[][] inputs, double[][] rawTargets) {
        int correct = 0;
        for (int i = 0; i < inputs.length; i++) {
            double[] out = net.feedForward(inputs[i]);
            double[] finalOut = new double[out.length];
            for (int k = 0; k < out.length; k++)
                finalOut[k] = targetScaler.unscale(k, out[k]);
            
            int predicted = oneHot ? argmax(finalOut) : (int) Math.round(finalOut[0]);
            int actual = oneHot ? argmax(rawTargets[i]) : (int) Math.round(rawTargets[i][0]);
            if (predicted == actual)
                correct++;
        }
        double rate = 100.0 * correct / inputs.length;
        System.out.printf(Locale.ROOT, "Korrekt: %d/%d (%.1f%%)%n", correct, inputs.length, rate);
        return new EvalResult(correct, inputs.length, rate);
    }
    
    /**
     * Regressions-Auswertung für {@code log1p}-transformierte Ziele: RMSLE sowie
     * Anzahl der auf ganze Einheiten exakt getroffenen Werte.
     */
    public EvalResult evaluateLog(double[][] inputs, double[][] rawTargets) {
        int correct = 0;
        double squared = 0.0;
        for (int i = 0; i < inputs.length; i++) {
            double out = targetScaler.unscale(0, net.feedForward(inputs[i])[0]);
            double error = out - rawTargets[i][0];
            squared += error * error;
            if (Math.round(Math.expm1(out)) == Math.round(Math.expm1(rawTargets[i][0])))
                correct++;
        }
        double rate = 100.0 * correct / inputs.length;
        System.out.printf(Locale.ROOT, "RMSLE: %.5f | Exakt: %d/%d (%.1f%%)%n", Math.sqrt(squared / inputs.length),
                correct, inputs.length, rate);
        return new EvalResult(correct, inputs.length, rate);
    }
    
    /**
     * Prognosen des ersten Ausgabeneurons in der Einheit der unskalierten Zielwerte.
     */
    public double[] predict(Samples samples) {
        double[] result = new double[samples.size()];
        for (int i = 0; i < result.length; i++)
            result[i] = targetScaler.unscale(0, net.feedForward(samples.input(i))[0]);
        return result;
    }
    
    /**
     * RMSLE für skalierte, {@code log1p}-transformierte Zielwerte: Wurzel des mittleren
     * quadratischen Abstands zwischen unskalierter Ausgabe und unskaliertem Zielwert.
     */
    public double rmsle(Samples samples) {
        double[] predicted = predict(samples);
        double squared = 0.0;
        for (int i = 0; i < predicted.length; i++) {
            double error = predicted[i] - targetScaler.unscale(0, samples.target(i)[0]);
            squared += error * error;
        }
        return Math.sqrt(squared / predicted.length);
    }
    
    /**
     * Rechnet einen mittleren {@code HalfSquaredError} der skalierten Ausgabe in den RMSLE um.
     * Gilt für Netze mit einem Ausgabeneuron und {@code log1p}-transformierten Zielwerten:
     * {@code RMSLE = Spannweite * sqrt(2 * E)}.
     */
    public double rmsleFromLoss(double halfSquaredError) {
        return (targetScaler.unscale(0, 1.0) - targetScaler.unscale(0, 0.0)) * Math.sqrt(2.0 * halfSquaredError);
    }
    
    private static int argmax(double[] values) {
        int best = 0;
        for (int i = 1; i < values.length; i++)
            if (values[i] > values[best])
                best = i;
        return best;
    }
    
    public record EvalResult(int correct, int total, double accuracy) {
    }
}
