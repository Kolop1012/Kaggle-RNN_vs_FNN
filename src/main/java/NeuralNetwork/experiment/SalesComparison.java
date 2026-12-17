package NeuralNetwork.experiment;

import NeuralNetwork.config.ComparisonConfig;
import NeuralNetwork.data.SalesSeries;
import NeuralNetwork.data.SalesWindows;
import NeuralNetwork.data.Samples;
import NeuralNetwork.data.Scaler;
import NeuralNetwork.eval.Evaluator;
import NeuralNetwork.model.ActivationFunction;
import NeuralNetwork.model.FFNeuralNetwork;
import NeuralNetwork.model.RecurrentNeuralNetwork;
import NeuralNetwork.model.TrainableNetwork;
import NeuralNetwork.train.Trainer;
import NeuralNetwork.viz.ComparisonPlot;

import java.io.IOException;
import java.util.*;
import java.util.stream.IntStream;

/**
 * Orchestriert den FFN/RNN-Vergleich auf den Store-Sales-Reihen: Modellwahl,
 * Abschlusstraining, Test, CSV-Ausgabe und Visualisierung.
 */
public class SalesComparison {
    
    private final ComparisonConfig cfg;
    private final SalesSeries series;
    private final Scaler scaler;
    private final double[][] scaled;
    private final int valStart;
    private final int testStart;
    
    private SalesComparison(ComparisonConfig cfg, SalesSeries series) {
        this.cfg = cfg;
        this.series = series;
        this.valStart = series.dayIndex(cfg.valStart());
        this.testStart = series.dayIndex(cfg.testStart());
        if (valStart <= 0 || valStart >= testStart || testStart >= series.days())
            throw new IllegalArgumentException("valStart und testStart müssen aufsteigend im Datenzeitraum liegen.");
        
        List<double[]> trainingValues = new ArrayList<>();
        for (int s = 0; s < series.count(); s++)
            for (int d = 0; d < valStart; d++)
                if (!Double.isNaN(series.sales(s)[d]))
                    trainingValues.add(new double[]{ Math.log1p(series.sales(s)[d]) });
        if (trainingValues.isEmpty())
            throw new IllegalArgumentException("Der Trainingszeitraum enthält keine Verkäufe.");
        
        this.scaler = Scaler.fit(trainingValues.toArray(double[][]::new));
        this.scaled = new double[series.count()][series.days()];
        for (int s = 0; s < series.count(); s++)
            for (int d = 0; d < series.days(); d++)
                scaled[s][d] = scaler.scale(0, Math.log1p(series.sales(s)[d]));
    }
    
    public static void run(ComparisonConfig cfg) throws IOException {
        checkGradients();
        SalesSeries series = SalesSeries.load(cfg.trainCsv());
        SalesComparison cmp = new SalesComparison(cfg, series);
        
        ModelSelector.Selection sel = new ModelSelector(cfg, cmp).select();
        ReportWriter.writeTuning(Outputs.file("tuning_results.csv"), sel.runs());
        System.out.printf(Locale.ROOT, "Gewählt: Fenster %d Tage | lr FFN %s | lr RNN %s%n",
                sel.window(), sel.ffnRate(), sel.rnnRate());
        
        int w = sel.window();
        List<Run> finals = IntStream.range(0, 2).parallel()
                                    .mapToObj(i -> cmp.train(i == 0, w, i == 0 ? sel.ffnRate() : sel.rnnRate(), cfg.epochs()))
                                    .toList();
        Run ffn = finals.get(0), rnn = finals.get(1);
        ReportWriter.writeHistory(Outputs.file("training_history.csv"), ffn, rnn, cfg.epochs());
        
        int[] testCases = series.windows(w, cmp.testStart, series.days());
        double[] testRmsle = new double[2], micros = new double[2];
        double[][] testPredictions = new double[2][];
        for (int i = 0; i < 2; i++) {
            Samples test = new SalesWindows(series, cmp.scaled, w, testCases);
            long t = System.nanoTime();
            testRmsle[i] = finals.get(i).evaluator().rmsle(test);
            micros[i] = (System.nanoTime() - t) / 1e3 / testCases.length;
            testPredictions[i] = finals.get(i).evaluator().predict(test);
        }
        ReportWriter.writePerformance(Outputs.file("performance.csv"), finals, micros, testRmsle);
        ReportWriter.writeResults(Outputs.file("results.csv"), series, testCases,
                testPredictions[0], testPredictions[1]);
        
        try {
            ComparisonPlot.save(Outputs.file("vergleich_ffn_rnn.png"),
                    String.format(Locale.ROOT, "Test-RMSLE: FFN %.4f | RNN %.4f (Fenster %d Tage, %d Testfälle)",
                            testRmsle[0], testRmsle[1], w, testCases.length),
                    ffn.history(), rnn.history(),
                    new ComparisonPlot.Performance(ffn.epochSeconds(), rnn.epochSeconds(),
                            List.of(new ComparisonPlot.Bar("Gewichte", ffn.net().parameterCount(),
                                            rnn.net().parameterCount(), "%.0f"),
                                    new ComparisonPlot.Bar("Training je Epoche in s",
                                            ffn.secondsPerEpoch(), rnn.secondsPerEpoch(), "%.2f"),
                                    new ComparisonPlot.Bar("Zeit je Prognose in µs",
                                            micros[0], micros[1], "%.2f"))),
                    ExampleFinder.find(series, cmp.scaled, cmp.testStart, w,
                            ffn.evaluator(), rnn.evaluator()));
        } catch (Throwable t) {
            System.err.println("Warnung: Visualisierung fehlgeschlagen (" + t.getClass().getSimpleName() + ").");
        }
    }
    
    private static void checkGradients() {
        Random random = new Random(7L);
        double[][] sequence = new double[5][3];
        for (double[] step : sequence)
            for (int j = 0; j < step.length; j++)
                step[j] = random.nextDouble() * 2.0 - 1.0;
        double error = new RecurrentNeuralNetwork(3, 4, 2,
                ActivationFunction.TANH, ActivationFunction.SIGMOID, 7L)
                .gradientCheck(sequence, new double[]{ 0.3, -0.6 }, 0.8, 1e-5);
        System.out.printf(Locale.ROOT, "BPTT-Gradientenprüfung: größte relative Abweichung %.2e%n", error);
        if (!(error < 1e-6))
            throw new IllegalArgumentException("BPTT-Gradienten weichen von den Differenzenquotienten ab.");
    }
    
    
    public Run train(boolean ffn, int window, double learningRate, int epochs) {
        long seed = cfg.seed();
        int sample = cfg.sample();
        int[] trainCases = series.windows(window, 0, valStart);
        int[] valCases = series.windows(window, valStart, testStart);
        if (trainCases.length == 0 || valCases.length == 0)
            throw new IllegalArgumentException("Keine lückenlosen Fenster der Länge " + window + " vorhanden.");
        
        Random random = new Random(seed);
        for (int i = trainCases.length - 1; i > 0; i--) {
            int j = random.nextInt(i + 1);
            int tmp = trainCases[i];
            trainCases[i] = trainCases[j];
            trainCases[j] = tmp;
        }
        if (sample > 0 && sample < trainCases.length)
            trainCases = Arrays.copyOf(trainCases, sample);
        
        TrainableNetwork net = ffn
                ? new FFNeuralNetwork(new int[]{ SalesWindows.inputCount(window), cfg.hidden(), 1 },
                ActivationFunction.SIGMOID, seed)
                : new RecurrentNeuralNetwork(SalesWindows.DAY_FEATURES, cfg.hidden(),
                SalesSeries.CALENDAR, ActivationFunction.TANH, ActivationFunction.SIGMOID, seed);
        Evaluator evaluator = new Evaluator(net, scaler, false);
        Trainer.TrainResult result = null;
        double valRmsle = Double.POSITIVE_INFINITY;
        try {
            result = new Trainer(net, cfg.mode(), learningRate)
                    .validateOn(new SalesWindows(series, scaled, window, valCases))
                    .shuffle(seed)
                    .quiet()
                    .train(new SalesWindows(series, scaled, window, trainCases), epochs);
            double rmsle = evaluator.rmsleFromLoss(result.validationHistory().getLast());
            if (Double.isFinite(rmsle))
                valRmsle = rmsle;
        } catch (IllegalArgumentException diverged) {
            // Training instabil – Lauf zählt mit unendlichem Fehler
        }
        return new Run(ffn ? "FFN" : "RNN", window, learningRate, net, evaluator,
                result, valRmsle, trainCases.length);
    }
}
