package NeuralNetwork.model;

import java.util.Arrays;
import java.util.Random;

/**
 * Einfaches rekurrentes Netz (Elman-Netz) mit einem Ausgabeneuron.
 * <p>
 * Zustandsberechnung je Zeitschritt: {@code h_t = f(Wx * x_t + Wh * h_(t-1) + b)},
 * der Anfangszustand {@code h_0} ist bei jedem Forward-Pass der Nullvektor.
 * Die Ausgabe entsteht aus dem letzten Zustand und zusätzlichen, nicht
 * rekurrent verarbeiteten Merkmalen: {@code y = g(Wo * [h_T, extra] + bo)}.
 * Gelernt wird mit Backpropagation Through Time (BPTT) über die gesamte
 * Sequenz für {@code E = 1/2 * (Zielwert - Ausgabe)^2}.
 * </p>
 */
public class RecurrentNeuralNetwork {
    
    private final int inputs;
    private final int hidden;
    private final int extras;
    private final ActivationFunction hiddenActivation;
    private final ActivationFunction outputActivation;
    
    /** Eingabegewichte {@code [hidden][inputs + 1]}, letzte Spalte ist der Bias. */
    private final double[][] wx;
    /** Rekurrente Gewichte {@code [hidden][hidden]}. */
    private final double[][] wh;
    /** Ausgabegewichte {@code [hidden + extras + 1]}, letztes Element ist der Bias. */
    private final double[] wo;
    
    private final double[][] gradWx;
    private final double[][] gradWh;
    private final double[] gradWo;
    
    private double[][] sequence;
    private double[] extra;
    private double[][] states = new double[0][];
    private double[][] raws = new double[0][];
    private double rawOutput;
    private double output;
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
        this.hiddenActivation = hiddenActivation;
        this.outputActivation = outputActivation;
        wx = new double[hidden][inputs + 1];
        wh = new double[hidden][hidden];
        wo = new double[hidden + extras + 1];
        gradWx = new double[hidden][inputs + 1];
        gradWh = new double[hidden][hidden];
        gradWo = new double[hidden + extras + 1];
        
        // Xavier-Bereich wie in Layer, Bias-Werte starten bei null
        Random random = new Random(seed);
        double limitX = Math.sqrt(6.0 / (inputs + hidden));
        double limitH = Math.sqrt(6.0 / (hidden + hidden));
        double limitO = Math.sqrt(6.0 / (hidden + extras + 1));
        for (int i = 0; i < hidden; i++) {
            for (int j = 0; j < inputs; j++)
                wx[i][j] = (random.nextDouble() * 2.0 - 1.0) * limitX;
            for (int j = 0; j < hidden; j++)
                wh[i][j] = (random.nextDouble() * 2.0 - 1.0) * limitH;
        }
        for (int j = 0; j < hidden + extras; j++)
            wo[j] = (random.nextDouble() * 2.0 - 1.0) * limitO;
    }
    
    /**
     * Verarbeitet die Sequenz Schritt für Schritt, beginnend mit dem Nullzustand.
     *
     * @param sequence Merkmale je Zeitschritt in zeitlicher Reihenfolge, {@code [T][inputs]}.
     * @param extra    Zusätzliche Merkmale für die Ausgabe, {@code [extras]}.
     * @return Die Ausgabe des Netzes.
     */
    public double feedForward(double[][] sequence, double[] extra) {
        forwardReady = false;
        if (sequence == null || sequence.length == 0 || extra == null || extra.length != extras) {
            throw new IllegalArgumentException("Sequenz oder Zusatzmerkmale passen nicht zum Netz.");
        }
        int steps = sequence.length;
        if (raws.length != steps) {
            states = new double[steps + 1][hidden];
            raws = new double[steps][hidden];
        }
        for (int t = 0; t < steps; t++) {
            double[] x = sequence[t];
            if (x.length != inputs) {
                throw new IllegalArgumentException("Anzahl der Eingabewerte stimmt nicht mit dem Netz überein.");
            }
            double[] previous = states[t];
            for (int i = 0; i < hidden; i++) {
                double sum = wx[i][inputs];
                for (int j = 0; j < inputs; j++)
                    sum += wx[i][j] * x[j];
                for (int j = 0; j < hidden; j++)
                    sum += wh[i][j] * previous[j];
                raws[t][i] = sum;
                states[t + 1][i] = hiddenActivation.apply(sum);
            }
        }
        double sum = wo[hidden + extras];
        for (int j = 0; j < hidden; j++)
            sum += wo[j] * states[steps][j];
        for (int j = 0; j < extras; j++)
            sum += wo[hidden + j] * extra[j];
        if (!Double.isFinite(sum)) {
            throw new IllegalArgumentException("Eingaben müssen endliche Zahlen sein.");
        }
        this.sequence = sequence;
        this.extra = extra;
        rawOutput = sum;
        output = outputActivation.apply(sum);
        forwardReady = true;
        return output;
    }
    
    /**
     * BPTT: berechnet für das Ergebnis des letzten Forward-Pass die Ableitungen von
     * {@code E = 1/2 * (Zielwert - Ausgabe)^2} nach allen Gewichten. Der Fehler wird
     * vom Ausgabeneuron über alle Zeitschritte bis zum Anfang der Sequenz zurückgeführt.
     *
     * @return Gradienten in der Form der Gewichte; die Arrays werden beim nächsten Aufruf überschrieben.
     */
    public Gradients gradients(double target) {
        if (!forwardReady) {
            throw new IllegalStateException("Vor jedem Lernschritt feedForward mit dem aktuellen Muster aufrufen.");
        }
        if (!Double.isFinite(target)) {
            throw new IllegalArgumentException("Zielwerte müssen endliche Zahlen sein.");
        }
        int steps = sequence.length;
        for (int i = 0; i < hidden; i++) {
            Arrays.fill(gradWx[i], 0.0);
            Arrays.fill(gradWh[i], 0.0);
        }
        
        double deltaOut = (output - target) * outputActivation.applyDerivative(rawOutput);
        double[] stateError = new double[hidden];
        for (int j = 0; j < hidden; j++) {
            gradWo[j] = deltaOut * states[steps][j];
            stateError[j] = deltaOut * wo[j];
        }
        for (int j = 0; j < extras; j++)
            gradWo[hidden + j] = deltaOut * extra[j];
        gradWo[hidden + extras] = deltaOut;
        
        double[] delta = new double[hidden];
        for (int t = steps - 1; t >= 0; t--) {
            double[] x = sequence[t];
            double[] previous = states[t];
            for (int i = 0; i < hidden; i++) {
                delta[i] = stateError[i] * hiddenActivation.applyDerivative(raws[t][i]);
                for (int j = 0; j < inputs; j++)
                    gradWx[i][j] += delta[i] * x[j];
                gradWx[i][inputs] += delta[i];
                for (int j = 0; j < hidden; j++)
                    gradWh[i][j] += delta[i] * previous[j];
            }
            // Fehler über die rekurrenten Gewichte zum vorherigen Zustand zurückführen
            for (int j = 0; j < hidden; j++) {
                double sum = 0.0;
                for (int i = 0; i < hidden; i++)
                    sum += delta[i] * wh[i][j];
                stateError[j] = sum;
            }
        }
        return new Gradients(gradWx, gradWh, gradWo);
    }
    
    /**
     * Ein Online-Lernschritt (BPTT + Gewichtsupdate) für das Ergebnis des letzten Forward-Pass.
     *
     * @param learningRate Lernrate {@code eta > 0}.
     * @param target       Zielwert des Ausgabeneurons.
     */
    public void train(double learningRate, double target) {
        if (!Double.isFinite(learningRate) || learningRate <= 0.0) {
            throw new IllegalArgumentException("Die Lernrate muss positiv und endlich sein.");
        }
        gradients(target);
        for (int i = 0; i < hidden; i++) {
            for (int j = 0; j <= inputs; j++)
                wx[i][j] -= learningRate * gradWx[i][j];
            for (int j = 0; j < hidden; j++)
                wh[i][j] -= learningRate * gradWh[i][j];
        }
        for (int j = 0; j < wo.length; j++)
            wo[j] -= learningRate * gradWo[j];
        forwardReady = false;
    }
    
    /**
     * Vergleicht die BPTT-Gradienten mit zentralen Differenzenquotienten, die durch
     * kleine Änderungen jedes einzelnen Gewichts ermittelt werden.
     *
     * @param epsilon Größe der Gewichtsänderung.
     * @return Größte relative Abweichung {@code |a - n| / max(|a| + |n|, 1e-12)} über alle Gewichte.
     */
    public double gradientCheck(double[][] sequence, double[] extra, double target, double epsilon) {
        feedForward(sequence, extra);
        Gradients g = gradients(target);
        double[][] analytic = new double[2 * hidden + 1][];
        double[][] weights = new double[2 * hidden + 1][];
        for (int i = 0; i < hidden; i++) {
            analytic[i] = g.wx()[i].clone();
            weights[i] = wx[i];
            analytic[hidden + i] = g.wh()[i].clone();
            weights[hidden + i] = wh[i];
        }
        analytic[2 * hidden] = g.wo()
                                .clone();
        weights[2 * hidden] = wo;
        
        double worst = 0.0;
        for (int r = 0; r < weights.length; r++) {
            for (int c = 0; c < weights[r].length; c++) {
                double original = weights[r][c];
                weights[r][c] = original + epsilon;
                double plus = loss(feedForward(sequence, extra), target);
                weights[r][c] = original - epsilon;
                double minus = loss(feedForward(sequence, extra), target);
                weights[r][c] = original;
                double numeric = (plus - minus) / (2.0 * epsilon);
                double error = Math.abs(analytic[r][c] - numeric) / Math.max(
                        Math.abs(analytic[r][c]) + Math.abs(numeric), 1e-12);
                worst = Math.max(worst, error);
            }
        }
        forwardReady = false;
        return worst;
    }
    
    private static double loss(double output, double target) {
        return 0.5 * (target - output) * (target - output);
    }
    
    public double[][] getInputWeights() {
        return wx;
    }
    
    public double[][] getRecurrentWeights() {
        return wh;
    }
    
    public double[] getOutputWeights() {
        return wo;
    }
    
    /**
     * Ableitungen des Fehlers nach den Eingabe-, den rekurrenten und den Ausgabegewichten.
     */
    public record Gradients(double[][] wx, double[][] wh, double[] wo) {
    }
}
