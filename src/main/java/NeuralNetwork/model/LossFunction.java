package NeuralNetwork.model;

/**
 * Verlustfunktionen für neuronale Netze. Die Delta-Regel im Training
 * entspricht {@link #HALF_SQUARED_ERROR}.
 */
public enum LossFunction {
    
    /** Halbe Fehlerquadratsumme: E = 1/2 * Σ (Ziel − Ausgabe)². */
    HALF_SQUARED_ERROR {
        @Override protected double compute(double[] outputs, double[] targets) {
            double sum = 0.0;
            for (int i = 0; i < outputs.length; i++) {
                double error = targets[i] - outputs[i];
                sum += error * error;
            }
            return 0.5 * sum;
        }
    },
    
    /** Mittlerer quadratischer Fehler: E = 1/n * Σ (Ausgabe − Ziel)². */
    MEAN_SQUARED_ERROR {
        @Override protected double compute(double[] outputs, double[] targets) {
            double sum = 0.0;
            for (int i = 0; i < outputs.length; i++) {
                double error = outputs[i] - targets[i];
                sum += error * error;
            }
            return sum / outputs.length;
        }
    };
    
    public final double calculate(double[] outputs, double[] targets) {
        if (outputs == null || targets == null || outputs.length == 0 || outputs.length != targets.length)
            throw new IllegalArgumentException("Ausgaben und Zielwerte müssen gleich lang und nicht leer sein.");
        return compute(outputs, targets);
    }
    
    protected abstract double compute(double[] outputs, double[] targets);
}
