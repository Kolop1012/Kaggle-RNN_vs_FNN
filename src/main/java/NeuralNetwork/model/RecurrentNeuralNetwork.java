package NeuralNetwork.model;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

/**
 * Einfaches rekurrentes Netz (Elman-Netz) mit einem Ausgabeneuron, aufgebaut aus
 * {@link Layer} und {@link Neuron}.
 * <p>
 * Die Eingabeschicht besteht aus Kontextneuronen, die den Zustand des vorherigen
 * Zeitschritts halten, und den Eingabeneuronen des aktuellen Zeitschritts. Die
 * Zustandsschicht wird über die Zeit entfaltet: je Zeitschritt gibt es eine
 * {@link Layer}-Kopie mit eigenen Neuronen, alle Kopien teilen sich dieselben Gewichte.
 * Zustandsberechnung: {@code h_t = f(W * [h_(t-1), x_t] + b)}, der Anfangszustand
 * {@code h_0} ist bei jedem Forward-Pass der Nullvektor. Die Ausgabe entsteht aus dem
 * letzten Zustand und zusätzlichen, nicht rekurrent verarbeiteten Merkmalen:
 * {@code y = g(Wo * [h_T, extra] + bo)}.
 * Gelernt wird mit Backpropagation Through Time (BPTT) über die gesamte Sequenz
 * für {@code E = 1/2 * (Zielwert - Ausgabe)^2}.
 * </p>
 */
public class RecurrentNeuralNetwork implements TrainableNetwork {
    
    private final int inputs;
    private final int hidden;
    private final int extras;
    
    /** Kontextneuronen (Zustand des vorherigen Zeitschritts), danach die Eingabeneuronen. */
    private final Layer inputLayer;
    /** Zustandsschicht je Zeitschritt; alle Einträge teilen sich die Gewichte des ersten. */
    private final List<Layer> steps = new ArrayList<>();
    /** Letzter Zustand, danach die zusätzlichen Merkmale - Eingabe der Ausgabeschicht. */
    private final Layer readoutLayer;
    private final Layer outputLayer;
    
    private final double[][] recurrentSums;
    private final double[][] outputSums;
    private int lastSteps;
    private boolean forwardReady;
    
    /**
     * @param inputs           Anzahl der Merkmale je Zeitschritt.
     * @param hidden           Anzahl der Zustandsneuronen.
     * @param extras           Anzahl zusätzlicher Merkmale, die direkt in die Ausgabe eingehen.
     * @param hiddenActivation Aktivierungsfunktion der Zustandsneuronen.
     * @param outputActivation Aktivierungsfunktion des Ausgabeneurons.
     * @param seed             Seed für die Initialisierung der Gewichte.
     */
    public RecurrentNeuralNetwork(int inputs, int hidden, int extras, ActivationFunction hiddenActivation,
                                  ActivationFunction outputActivation, long seed) {
        if (inputs < 1 || hidden < 1 || extras < 0) {
            throw new IllegalArgumentException("Das Netz benötigt mindestens eine Eingabe und ein Zustandsneuron.");
        }
        if (hiddenActivation == null || outputActivation == null) {
            throw new IllegalArgumentException("Eine Aktivierungsfunktion ist erforderlich.");
        }
        this.inputs = inputs;
        this.hidden = hidden;
        this.extras = extras;
        Random random = new Random(seed);
        inputLayer = new Layer(hidden + inputs, hiddenActivation);
        steps.add(new Layer(hidden, hidden + inputs, hiddenActivation, random));
        readoutLayer = new Layer(hidden + extras, outputActivation);
        outputLayer = new Layer(1, hidden + extras, outputActivation, random);
        recurrentSums = new double[hidden][hidden + inputs + 1];
        outputSums = new double[1][hidden + extras + 1];
    }
    
    /**
     * Verarbeitet die Sequenz Schritt für Schritt, beginnend mit dem Nullzustand.
     *
     * @param inputValues Merkmale aller Zeitschritte in zeitlicher Reihenfolge
     *                    ({@code T * inputs} Werte), gefolgt von den {@code extras}
     *                    zusätzlichen Merkmalen.
     * @return Ein Array mit dem Aktivierungswert des Ausgabeneurons.
     */
    @Override
    public double[] feedForward(double[] inputValues) {
        forwardReady = false;
        if (inputValues == null || inputValues.length <= extras || (inputValues.length - extras) % inputs != 0) {
            throw new IllegalArgumentException("Anzahl der Eingabewerte stimmt nicht mit dem Netz überein.");
        }
        for (double value : inputValues) {
            if (!Double.isFinite(value)) {
                throw new IllegalArgumentException("Eingaben müssen endliche Zahlen sein.");
            }
        }
        
        
        int length = (inputValues.length - extras) / inputs;
        while (steps.size() < length) {
            steps.add(new Layer(steps.getFirst()));
        }
        
        double[] zeroHidden = new double[hidden];
        double[] prevHiddenBuffer = new double[hidden];
        double[] stepInput = new double[inputs];
        for (int t = 0; t < length; t++) {
            double[] prevHidden = zeroHidden;
            if (t > 0) {
                steps.get(t - 1).copyValuesTo(0, prevHiddenBuffer);
                prevHidden = prevHiddenBuffer;
            }
            System.arraycopy(inputValues, t * inputs, stepInput, 0, inputs);
            
            inputLayer.setValuesFrom(0, prevHidden);
            inputLayer.setValuesFrom(hidden, stepInput);
            steps.get(t).forward(inputLayer);
        }
        
        double[] lastHidden = new double[hidden];
        steps.get(length - 1).copyValuesTo(0, lastHidden);
        
        double[] extraBuffer = new double[extras];
        if (extras > 0) {
            System.arraycopy(inputValues, length * inputs, extraBuffer, 0, extras);
        }
        
        readoutLayer.setValuesFrom(0, lastHidden);
        readoutLayer.setValuesFrom(hidden, extraBuffer);
        outputLayer.forward(readoutLayer);
        
        lastSteps = length;
        forwardReady = true;
        return outputLayer.getValues();
    }
    
    /**
     * Wie {@link #feedForward(double[])}, mit getrennt übergebener Sequenz.
     *
     * @param sequence Merkmale je Zeitschritt in zeitlicher Reihenfolge, {@code [T][inputs]}.
     * @param extra    Zusätzliche Merkmale für die Ausgabe, {@code [extras]}.
     * @return Die Ausgabe des Netzes.
     */
    public double feedForward(double[][] sequence, double[] extra) {
        return feedForward(flatten(sequence, extra))[0];
    }
    
    /**
     * Ein Online-Lernschritt ohne Momentum (entspricht {@code train(eta, targets, 0.0)}).
     *
     * @param learningRate Lernrate {@code eta > 0}.
     * @param targets      Zielwert des Ausgabeneurons.
     */
    public void train(double learningRate, double[] targets) {
        train(learningRate, targets, 0.0);
    }
    
    /**
     * Ein Online-Lernschritt mit BPTT für das Ergebnis des letzten Forward-Pass.
     * Erst werden die Deltas aller Zeitschritte berechnet und die Gewichtsänderungen
     * gesammelt, danach werden die geteilten Gewichte in einem Schritt aktualisiert.
     *
     * @param learningRate Lernrate {@code eta > 0}.
     * @param targets      Zielwert des Ausgabeneurons.
     * @param momentum     Momentum-Faktor im Bereich {@code [0, 1)}.
     */
    @Override
    public void train(double learningRate, double[] targets, double momentum) {
        if (!Double.isFinite(learningRate) || learningRate <= 0.0) {
            throw new IllegalArgumentException("Die Lernrate muss positiv und endlich sein.");
        }
        if (!Double.isFinite(momentum) || momentum < 0.0 || momentum >= 1.0) {
            throw new IllegalArgumentException("Momentum muss im Bereich [0, 1) liegen.");
        }
        backpropagate(targets);
        steps.getFirst()
             .applyGradients(recurrentSums, learningRate, momentum);
        outputLayer.applyGradients(outputSums, learningRate, momentum);
        forwardReady = false;
    }
    
    /**
     * BPTT: führt den Fehler vom Ausgabeneuron über alle Zeitschritte bis zum Anfang
     * der Sequenz zurück und sammelt die Gewichtsänderungen der Delta-Regel.
     */
    private void backpropagate(double[] targets) {
        if (targets == null || targets.length != 1) {
            throw new IllegalArgumentException("Anzahl der Zielwerte stimmt nicht mit der Output-Schicht überein.");
        }
        if (!Double.isFinite(targets[0])) {
            throw new IllegalArgumentException("Zielwerte müssen endliche Zahlen sein.");
        }
        if (!forwardReady) {
            throw new IllegalStateException("Vor jedem Lernschritt feedForward mit dem aktuellen Muster aufrufen.");
        }
        for (double[] row : recurrentSums)
            Arrays.fill(row, 0.0);
        Arrays.fill(outputSums[0], 0.0);
        
        double[] deltas = outputLayer.calculateDeltas(null, null, targets);
        outputLayer.addGradients(deltas, outputSums);
        // Die ersten Spalten der Gewichtsmatrizen gehören jeweils zu den Zustandsneuronen
        double[][] nextWeights = outputLayer.getWeights();
        for (int t = lastSteps - 1; t >= 0; t--) {
            deltas = steps.get(t)
                          .calculateDeltas(deltas, nextWeights, null);
            steps.get(t)
                 .addGradients(deltas, recurrentSums);
            nextWeights = steps.getFirst()
                               .getWeights();
        }
    }
    
    /**
     * Vergleicht die BPTT-Gradienten mit zentralen Differenzenquotienten, die durch
     * kleine Änderungen jedes einzelnen Gewichts ermittelt werden.
     *
     * @param epsilon Größe der Gewichtsänderung.
     * @return Größte relative Abweichung {@code |a - n| / max(|a| + |n|, 1e-12)} über alle Gewichte.
     */
    public double gradientCheck(double[][] sequence, double[] extra, double target, double epsilon) {
        double[] inputValues = flatten(sequence, extra);
        double[] targets = { target };
        feedForward(inputValues);
        backpropagate(targets);
        double[][][] weights = { steps.getFirst()
                                      .getWeights(), outputLayer.getWeights() };
        double[][][] sums = { recurrentSums, outputSums };
        
        double worst = 0.0;
        for (int m = 0; m < weights.length; m++) {
            for (int r = 0; r < weights[m].length; r++) {
                for (int c = 0; c < weights[m][r].length; c++) {
                    // Die Delta-Regel sammelt die Abstiegsrichtung, also -dE/dw
                    double analytic = -sums[m][r][c];
                    double original = weights[m][r][c];
                    weights[m][r][c] = original + epsilon;
                    double plus = LossFunction.HALF_SQUARED_ERROR.calculate(feedForward(inputValues), targets);
                    weights[m][r][c] = original - epsilon;
                    double minus = LossFunction.HALF_SQUARED_ERROR.calculate(feedForward(inputValues), targets);
                    weights[m][r][c] = original;
                    double numeric = (plus - minus) / (2.0 * epsilon);
                    worst = Math.max(worst,
                            Math.abs(analytic - numeric) / Math.max(Math.abs(analytic) + Math.abs(numeric), 1e-12));
                }
            }
        }
        forwardReady = false;
        return worst;
    }
    
    private double[] flatten(double[][] sequence, double[] extra) {
        if (sequence == null || sequence.length == 0 || extra == null || extra.length != extras) {
            throw new IllegalArgumentException("Sequenz oder Zusatzmerkmale passen nicht zum Netz.");
        }
        double[] values = new double[sequence.length * inputs + extras];
        for (int t = 0; t < sequence.length; t++) {
            if (sequence[t] == null || sequence[t].length != inputs) {
                throw new IllegalArgumentException("Anzahl der Eingabewerte stimmt nicht mit dem Netz überein.");
            }
            System.arraycopy(sequence[t], 0, values, t * inputs, inputs);
        }
        if (extras > 0) {
            System.arraycopy(extra, 0, values, sequence.length * inputs, extras);
        }
        return values;
    }
    
    @Override
    public int parameterCount() {
        return hidden * (hidden + inputs + 1) + hidden + extras + 1;
    }
    
    /**
     * Gibt die Schichten des Netzes zurück: Eingabeschicht (Kontext- und Eingabeneuronen),
     * Zustandsschicht des ersten Zeitschritts (mit den geteilten Gewichten) und Ausgabeschicht.
     */
    public Layer[] getLayers() {
        return new Layer[]{ inputLayer, steps.getFirst(), outputLayer };
    }
}
