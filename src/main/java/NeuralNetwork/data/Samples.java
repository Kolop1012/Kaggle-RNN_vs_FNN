package NeuralNetwork.data;

/**
 * Eine Menge von Trainings- oder Testmustern: Eingabe- und Zielvektor je Index.
 * Implementierungen können die Vektoren on-the-fly berechnen (z. B.
 * {@link SalesWindows}) oder aus Arrays stammen ({@link #of(double[][], double[][])}).
 */
public interface Samples {
    
    int size();
    
    /** Eingabevektor des {@code i}-ten Musters. */
    double[] input(int i);
    
    /** Zielvektor des {@code i}-ten Musters. */
    double[] target(int i);
    
    /** Adapter auf zwei bereits vorliegende Arrays (Demo-Pfad). */
    static Samples of(double[][] inputs, double[][] targets) {
        return new Samples() {
            @Override public int size() { return inputs.length; }
            @Override public double[] input(int i) { return inputs[i]; }
            @Override public double[] target(int i) { return targets[i]; }
        };
    }
}
