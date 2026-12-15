package NeuralNetwork.train;

import NeuralNetwork.data.Samples;
import NeuralNetwork.config.TrainMode;
import NeuralNetwork.model.TrainableNetwork;
import NeuralNetwork.model.LossFunction;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Random;

/**
 * Führt die Trainingsschleife aus und protokolliert den Loss-Verlauf.
 */
public class Trainer {
    
    private final TrainableNetwork net;
    private final double initialLearningRate;
    private final double momentum;
    private final LearningRateScheduler scheduler;
    private Samples validation;
    private Random shuffle;
    private boolean quiet;
    
    public Trainer(TrainableNetwork net, TrainMode mode, double initialLearningRate) {
        this.net = net;
        this.initialLearningRate = initialLearningRate;
        this.momentum = mode.momentum();
        this.scheduler = mode.usesAdaptiveScheduler()
                ? new LearningRateScheduler(200, 0.5, 0.01, 1e-5)
                : null;
    }
    
    /**
     * Protokolliert nach jeder Epoche zusätzlich den Loss auf diesen Mustern,
     * ohne mit ihnen zu lernen.
     */
    public Trainer validateOn(Samples validation) {
        this.validation = validation;
        return this;
    }
    
    /**
     * Mischt die Reihenfolge der Muster vor jeder Epoche (reproduzierbar über den Seed).
     * Ohne Aufruf bleibt die Reihenfolge fest.
     */
    public Trainer shuffle(long seed) {
        this.shuffle = new Random(seed);
        return this;
    }
    
    /**
     * Unterdrückt die Konsolenausgabe des Verlaufs.
     */
    public Trainer quiet() {
        this.quiet = true;
        return this;
    }
    
    public TrainResult train(double[][] inputs, double[][] targets, int epochs) {
        return train(Samples.of(inputs, targets), epochs);
    }
    
    public TrainResult train(Samples samples, int epochs) {
        List<Double> history = new ArrayList<>();
        List<Double> validationHistory = new ArrayList<>();
        List<Double> epochSeconds = new ArrayList<>();
        double lr = initialLearningRate;
        int[] order = new int[samples.size()];
        for (int i = 0; i < order.length; i++)
            order[i] = i;
        
        for (int epoch = 1; epoch <= epochs; epoch++) {
            if (shuffle != null) {
                for (int i = order.length - 1; i > 0; i--) {
                    int j = shuffle.nextInt(i + 1);
                    int tmp = order[i];
                    order[i] = order[j];
                    order[j] = tmp;
                }
            }
            long started = System.nanoTime();
            for (int i : order) {
                net.feedForward(samples.input(i));
                net.train(lr, samples.target(i), momentum);
            }
            epochSeconds.add((System.nanoTime() - started) / 1e9);
            double loss = meanLoss(samples);
            history.add(loss);
            if (!Double.isFinite(loss)) {
                throw new IllegalArgumentException("Training instabil – Eingaben skalieren.");
            }
            if (validation != null)
                validationHistory.add(meanLoss(validation));
            if (!quiet && (epoch == 1 || epoch % 1000 == 0 || epoch == epochs)) {
                System.out.printf(Locale.ROOT, "Epoche %5d | E %.6f | lr %.5f%n", epoch, loss, lr);
            }
            if (scheduler != null) {
                double next = scheduler.nextRate(lr, loss);
                if (next < lr && !quiet)
                    System.out.printf(Locale.ROOT, "  lr %.5f -> %.5f%n", lr, next);
                lr = next;
            }
        }
        return new TrainResult(history, lr, history.getLast(), validationHistory, epochSeconds);
    }
    
    private double meanLoss(Samples samples) {
        double total = 0.0;
        for (int i = 0; i < samples.size(); i++) {
            total += LossFunction.HALF_SQUARED_ERROR.calculate(net.feedForward(samples.input(i)), samples.target(i));
        }
        return total / samples.size();
    }
    
    /**
     * @param lossHistory       Mittlerer Loss auf den Trainingsmustern nach jeder Epoche.
     * @param validationHistory Mittlerer Loss auf den Validierungsmustern nach jeder Epoche
     *                          (leer ohne {@link #validateOn(Samples)}).
     * @param epochSeconds      Reine Lernzeit je Epoche in Sekunden, ohne Auswertung.
     */
    public record TrainResult(List<Double> lossHistory, double finalLearningRate, double finalLoss,
                              List<Double> validationHistory, List<Double> epochSeconds) {
    }
}
