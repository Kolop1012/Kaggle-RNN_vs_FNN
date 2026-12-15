package NeuralNetwork.model;

/**
 * Gemeinsamer Vertrag für trainierbare Netze. Ermöglicht {@link NeuralNetwork.train.Trainer}
 * und {@link NeuralNetwork.eval.Evaluator}, mit FFN und RNN identisch umzugehen.
 */
public interface TrainableNetwork {
    
    /** Ein Vorwärtsdurchlauf; liefert die Aktivierungen der Ausgabeschicht. */
    double[] feedForward(double[] inputValues);
    
    /** Ein Online-Lernschritt für das Ergebnis des letzten {@link #feedForward(double[])}. */
    void train(double learningRate, double[] targets, double momentum);
    
    /** Anzahl trainierbarer Parameter (Gewichte + Biases). */
    int parameterCount();
}
