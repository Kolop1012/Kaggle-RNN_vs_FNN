package NeuralNetwork;

import NeuralNetwork.config.AppConfig;
import NeuralNetwork.data.SalesSeries;
import NeuralNetwork.data.SalesWindows;
import NeuralNetwork.data.Samples;
import NeuralNetwork.data.Scaler;
import NeuralNetwork.eval.Evaluator;
import NeuralNetwork.model.ActivationFunction;
import NeuralNetwork.model.CostFunction;
import NeuralNetwork.model.FFNeuralNetwork;
import NeuralNetwork.model.RecurrentNeuralNetwork;
import NeuralNetwork.model.TrainableNetwork;
import NeuralNetwork.train.Trainer;
import NeuralNetwork.viz.ComparisonPlot;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;
import java.util.stream.IntStream;

/**
 * Vergleicht ein FFN und ein RNN (BPTT) bei der Ein-Tages-Prognose der Store-Sales-Reihen.
 * <p>
 * Beide Netze sehen je Prognose dieselben Informationen: die Tagesverkäufe und
 * Kalendermerkmale eines festen Zeitfensters sowie die Kalendermerkmale des Zieltags.
 * Aufteilung nach Datum in Training, Validierung (Wahl von Fensterlänge und Lernrate)
 * und Test; Skalierung ausschließlich aus dem Trainingszeitraum. Konfiguration über
 * {@link AppConfig}, Training über {@link Trainer}, Auswertung über {@link Evaluator}.
 * </p>
 */
public class SalesComparison {
    
    private final AppConfig cfg;
    private final SalesSeries series;
    private final Scaler scaler;
    private final double[][] scaled;
    private final int valStart;
    private final int testStart;
    
    private SalesComparison(AppConfig cfg, SalesSeries series) {
        this.cfg = cfg;
        this.series = series;
        valStart = series.dayIndex(cfg.comparison()
                                      .valStart());
        testStart = series.dayIndex(cfg.comparison()
                                       .testStart());
        if (valStart <= 0 || valStart >= testStart || testStart >= series.days())
            throw new IllegalArgumentException("valStart und testStart müssen aufsteigend im Datenzeitraum liegen.");
        
        // Skalierung von log1p(sales) auf [0, 1] - Kennwerte nur aus dem Trainingszeitraum
        List<double[]> trainingValues = new ArrayList<>();
        for (int s = 0; s < series.count(); s++) {
            for (int d = 0; d < valStart; d++) {
                if (!Double.isNaN(series.sales(s)[d]))
                    trainingValues.add(new double[]{ Math.log1p(series.sales(s)[d]) });
            }
        }
        if (trainingValues.isEmpty())
            throw new IllegalArgumentException("Der Trainingszeitraum enthält keine Verkäufe.");
        scaler = Scaler.fit(trainingValues.toArray(double[][]::new));
        scaled = new double[series.count()][series.days()];
        for (int s = 0; s < series.count(); s++) {
            for (int d = 0; d < series.days(); d++)
                scaled[s][d] = scaler.scale(0, Math.log1p(series.sales(s)[d]));
        }
    }
    
    static void main(String[] args) {
        System.setProperty("java.awt.headless", "true");
        try {
            run(AppConfig.parseComparison(args));
        } catch (IllegalArgumentException | IOException e) {
            System.err.println("Fehler: " + e.getMessage());
            System.err.println("Aufruf: NeuralNetwork.SalesComparison " + AppConfig.COMPARISON_USAGE);
            System.exit(1);
        }
    }
    
    private static void run(AppConfig cfg) throws IOException {
        AppConfig.Comparison c = cfg.comparison();
        int[] windows = c.windows();
        double[] rates = c.learningRates();
        
        checkGradients();
        
        SalesSeries series = SalesSeries.load(c.trainCsv());
        SalesComparison cmp = new SalesComparison(cfg, series);
        System.out.printf(Locale.ROOT,
                "Reihen: %d (Filiale x Produktgruppe) | Zeitraum: %s bis %s (%d Tage)%n" + "Doppelte Einträge: %d | "
                        + "fehlende Beobachtungen: %d | erfasste Nullverkäufe: %d%n"
                        + "Training bis %s | Validierung bis %s | Test bis %s | Modus: %s%n", series.count(),
                series.start(), series.start()
                                      .plusDays(series.days() - 1), series.days(), series.duplicates(),
                series.missing(), series.zeros(), series.start()
                                                        .plusDays(cmp.valStart - 1), series.start()
                                                                                           .plusDays(
                                                                                                   cmp.testStart - 1),
                series.start()
                      .plusDays(series.days() - 1), cfg.mode());
        
        // 1. Modellwahl auf dem Validierungszeitraum: gleiches Raster für beide Netze
        List<Run> tuning = IntStream.range(0, windows.length * rates.length * 2)
                                    .parallel()
                                    .mapToObj(i -> cmp.train(i % 2 == 0, windows[i / 2 / rates.length],
                                            rates[i / 2 % rates.length], c.tuneEpochs()))
                                    .toList();
        StringBuilder tuningCsv = new StringBuilder("model,window,learning_rate,val_loss,val_rmsle\n");
        System.out.println("Modellwahl (" + c.tuneEpochs() + " Epochen) - RMSLE im Validierungszeitraum:");
        for (Run r : tuning) {
            System.out.printf(Locale.ROOT, "  %s | Fenster %2d | lr %-6s | RMSLE %.5f%n", r.name(), r.window(),
                    r.learningRate(), r.valRmsle());
            tuningCsv.append(String.format(Locale.ROOT, "%s,%d,%s,%.6f,%.6f%n", r.name(), r.window(),
                    r.learningRate(), r.result() == null ? Double.NaN : r.result()
                                                                         .validationHistory()
                                                                         .getLast(), r.valRmsle()));
        }
        Files.writeString(Path.of("tuning_results.csv"), tuningCsv);
        
        // Gemeinsame Fensterlänge: kleinste Summe der jeweils besten Validierungs-RMSLE beider Netze
        int window = windows[0];
        double bestScore = Double.POSITIVE_INFINITY;
        for (int w : windows) {
            double score = best(tuning, "FFN", w).valRmsle() + best(tuning, "RNN", w).valRmsle();
            if (score < bestScore) {
                bestScore = score;
                window = w;
            }
        }
        double ffnRate = best(tuning, "FFN", window).learningRate();
        double rnnRate = best(tuning, "RNN", window).learningRate();
        System.out.printf(Locale.ROOT, "Gewählt: Fenster %d Tage | lr FFN %s | lr RNN %s%n", window, ffnRate,
                rnnRate);
        
        // 2. Abschließendes Training mit Verlauf je Epoche
        int w = window;
        List<Run> finals = IntStream.range(0, 2)
                                    .parallel()
                                    .mapToObj(i -> cmp.train(i == 0, w, i == 0 ? ffnRate : rnnRate, cfg.epochs()))
                                    .toList();
        Run ffn = finals.get(0), rnn = finals.get(1);
        if (ffn.result() == null || rnn.result() == null)
            throw new IllegalArgumentException("Abschließendes Training instabil – Lernraten verkleinern.");
        double[][] ffnHistory = ffn.history(), rnnHistory = rnn.history();
        StringBuilder historyCsv = new StringBuilder(
                "epoch,ffn_train_loss,ffn_train_rmsle,ffn_val_loss,ffn_val_rmsle,rnn_train_loss,rnn_train_rmsle,"
                        + "rnn_val_loss,rnn_val_rmsle,ffn_train_seconds,rnn_train_seconds\n");
        System.out.println("Epoche | FFN: Loss Train/Val, RMSLE Train/Val | RNN: Loss Train/Val, RMSLE Train/Val");
        for (int e = 0; e < cfg.epochs(); e++) {
            double[] f = ffnHistory[e], r = rnnHistory[e];
            System.out.printf(Locale.ROOT, "%6d | %.6f %.6f %.5f %.5f | %.6f %.6f %.5f %.5f%n", e + 1, f[0], f[2],
                    f[1], f[3], r[0], r[2], r[1], r[3]);
            historyCsv.append(
                    String.format(Locale.ROOT, "%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.3f,%.3f%n", e + 1, f[0],
                            f[1], f[2], f[3], r[0], r[1], r[2], r[3], ffn.epochSeconds()[e], rnn.epochSeconds()[e]));
        }
        Files.writeString(Path.of("training_history.csv"), historyCsv);
        
        // 3. Test: Ein-Tages-Prognosen mit festen Gewichten auf denselben Testfällen
        int[] testCases = series.windows(window, cmp.testStart, series.days());
        double[] testRmsle = new double[2], micros = new double[2];
        for (int i = 0; i < 2; i++) {
            Samples test = new SalesWindows(series, cmp.scaled, window, testCases);
            long started = System.nanoTime();
            testRmsle[i] = finals.get(i)
                                 .evaluator()
                                 .rmsle(test);
            micros[i] = (System.nanoTime() - started) / 1e3 / testCases.length;
        }
        System.out.printf(Locale.ROOT, "Test (%d Fälle) | RMSLE FFN %.5f | RMSLE RNN %.5f%n", testCases.length,
                testRmsle[0], testRmsle[1]);
        
        // 4. Rechenaufwand: Modellgröße, Trainingszeit je Epoche, Durchsatz und Zeit je Prognose
        StringBuilder performanceCsv = new StringBuilder(
                "model,parameters,train_seconds_per_epoch,train_cases_per_second,prediction_microseconds,"
                        + "test_rmsle\n");
        for (int i = 0; i < 2; i++) {
            Run r = finals.get(i);
            double throughput = r.trainCases() / r.secondsPerEpoch();
            System.out.printf(Locale.ROOT,
                    "Aufwand %s | %d Gewichte | Training %.2f s je Epoche (%.0f Fälle/s) | Prognose %.2f µs%n",
                    r.name(), r.net()
                               .parameterCount(), r.secondsPerEpoch(), throughput, micros[i]);
            performanceCsv.append(String.format(Locale.ROOT, "%s,%d,%.3f,%.0f,%.3f,%.5f%n", r.name(), r.net()
                                                                                                     .parameterCount(),
                    r.secondsPerEpoch(), throughput, micros[i], testRmsle[i]));
        }
        Files.writeString(Path.of("performance.csv"), performanceCsv);
        ComparisonPlot.Performance performance = new ComparisonPlot.Performance(ffn.epochSeconds(),
                rnn.epochSeconds(), List.of(new ComparisonPlot.Bar("Gewichte", ffn.net()
                                                                                .parameterCount(), rnn.net()
                                                                                                      .parameterCount(),
                        "%.0f"),
                new ComparisonPlot.Bar("Training je Epoche in s", ffn.secondsPerEpoch(), rnn.secondsPerEpoch(),
                        "%.2f"), new ComparisonPlot.Bar("Zeit je Prognose in µs", micros[0], micros[1], "%.2f")));
        System.out.printf(Locale.ROOT, "Einordnung | RMSLE Vortageswert %.5f%s%n", cmp.naive(window, testCases, 1),
                window >= 7 ? String.format(Locale.ROOT, " | RMSLE Wert der Vorwoche %.5f",
                        cmp.naive(window, testCases, 7)) : "");
        
        try {
            ComparisonPlot.save("vergleich_ffn_rnn.png",
                    String.format(Locale.ROOT, "Test-RMSLE: FFN %.4f | RNN %.4f (Fenster %d Tage, %d Testfälle)",
                            testRmsle[0], testRmsle[1], window, testCases.length), ffnHistory, rnnHistory,
                    performance, cmp.examples(ffn.evaluator(), rnn.evaluator(), window));
        } catch (Throwable t) {
            System.err.println("Warnung: Visualisierung fehlgeschlagen (" + t.getClass()
                                                                             .getSimpleName() + ").");
        }
    }
    
    /**
     * Prüft die BPTT-Gradienten an einer kurzen Beispielsequenz gegen Differenzenquotienten.
     */
    private static void checkGradients() {
        Random random = new Random(7L);
        double[][] sequence = new double[5][3];
        for (double[] step : sequence) {
            for (int j = 0; j < step.length; j++)
                step[j] = random.nextDouble() * 2.0 - 1.0;
        }
        double error = new RecurrentNeuralNetwork(3, 4, 2, ActivationFunction.TANH, ActivationFunction.SIGMOID,
                7L).gradientCheck(sequence, new double[]{ 0.3, -0.6 }, 0.8, 1e-5);
        System.out.printf(Locale.ROOT, "BPTT-Gradientenprüfung: größte relative Abweichung %.2e%n", error);
        if (!(error < 1e-6))
            throw new IllegalArgumentException("BPTT-Gradienten weichen von den Differenzenquotienten ab.");
    }
    
    private static Run best(List<Run> runs, String name, int window) {
        return runs.stream()
                   .filter(r -> r.name()
                                 .equals(name) && r.window() == window)
                   .min(Comparator.comparingDouble(Run::valRmsle))
                   .orElseThrow();
    }
    
    /**
     * Trainiert ein Netz online (ein Update je Prognosefall, Reihenfolge je Epoche gemischt).
     * Beide Netze erhalten dieselbe Stichprobe an Trainingsfällen in derselben Reihenfolge
     * und dieselben Eingabevektoren; das RNN liest sie als Sequenz.
     */
    private Run train(boolean ffn, int window, double learningRate, int epochs) {
        long seed = cfg.comparison()
                       .seed();
        int sample = cfg.comparison()
                        .sample();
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
        
        TrainableNetwork net = ffn ? new FFNeuralNetwork(
                new int[]{ SalesWindows.inputCount(window), cfg.hiddenNeurons(), 1 }, ActivationFunction.SIGMOID,
                seed) : new RecurrentNeuralNetwork(SalesWindows.DAY_FEATURES, cfg.hiddenNeurons(),
                SalesSeries.CALENDAR, ActivationFunction.TANH, ActivationFunction.SIGMOID, seed);
        Evaluator evaluator = new Evaluator(net, scaler, false);
        Trainer.TrainResult result = null;
        double valRmsle = Double.POSITIVE_INFINITY;
        try {
            result = new Trainer(net, cfg.mode(), learningRate).validateOn(
                                                                       new SalesWindows(series, scaled, window, valCases))
                                                               .shuffle(seed)
                                                               .quiet()
                                                               .train(new SalesWindows(series, scaled, window,
                                                                       trainCases), epochs);
            double rmsle = evaluator.rmsleFromLoss(result.validationHistory()
                                                         .getLast());
            if (Double.isFinite(rmsle))
                valRmsle = rmsle;
        } catch (IllegalArgumentException diverged) {
            // Training instabil - der Lauf zählt mit unendlichem Fehler
        }
        return new Run(ffn ? "FFN" : "RNN", window, learningRate, net, evaluator, result, valRmsle,
                trainCases.length);
    }
    
    /** RMSLE der Prognose "Verkauf wie vor {@code lag} Tagen" auf den übergebenen Fällen. */
    private double naive(int window, int[] cases, int lag) {
        SalesWindows samples = new SalesWindows(series, scaled, window, cases);
        double total = 0.0;
        for (int i = 0; i < cases.length; i++)
            total += CostFunction.HalfSquaredError.calculate(samples.naive(i, lag), samples.target(i));
        return new Evaluator(null, scaler, false).rmsleFromLoss(total / cases.length);
    }
    
    /**
     * Wählt lückenlose Reihen des Testzeitraums aus: den ausgeprägtesten Wochenverlauf,
     * die größte einzelne Verkaufsspitze und den höchsten Umsatz.
     */
    private List<ComparisonPlot.Example> examples(Evaluator ffn, Evaluator rnn, int window) {
        int days = series.days(), n = days - testStart;
        int weekly = -1, spike = -1, top = -1;
        double bestWeekly = Double.NEGATIVE_INFINITY, bestSpike = Double.NEGATIVE_INFINITY, bestTop =
                Double.NEGATIVE_INFINITY;
        for (int s = 0; s < series.count(); s++) {
            double[] v = Arrays.copyOfRange(series.sales(s), testStart, days);
            double mean = Arrays.stream(v)
                                .average()
                                .orElse(Double.NaN);
            if (Double.isNaN(mean) || mean < 20.0 || n < 15)
                continue;
            double[] log = Arrays.stream(v)
                                 .map(Math::log1p)
                                 .toArray();
            double logMean = Arrays.stream(log)
                                   .average()
                                   .orElse(0.0);
            double cov = 0.0, var = 0.0;
            for (int i = 0; i < n; i++) {
                var += (log[i] - logMean) * (log[i] - logMean);
                if (i >= 7)
                    cov += (log[i] - logMean) * (log[i - 7] - logMean);
            }
            double[] sorted = v.clone();
            Arrays.sort(sorted);
            double peak = sorted[n - 1] / (sorted[n / 2] + 1.0);
            if (sorted[0] > 0.0 && var > 0.0 && cov / var > bestWeekly) {
                bestWeekly = cov / var;
                weekly = s;
            }
            if (peak > bestSpike) {
                bestSpike = peak;
                spike = s;
            }
            if (mean > bestTop) {
                bestTop = mean;
                top = s;
            }
        }
        
        List<ComparisonPlot.Example> result = new ArrayList<>();
        Set<Integer> used = new HashSet<>();
        int[] chosen = { weekly, spike, top };
        String[] reason = { "ausgeprägter Wochenverlauf", "größte Verkaufsspitze", "höchster Umsatz" };
        for (int k = 0; k < chosen.length; k++) {
            int s = chosen[k];
            if (s < 0 || !used.add(s))
                continue;
            // Testfälle dieser Reihe: Zieltage mit lückenlosem Fenster
            int[] cases = Arrays.stream(series.windows(window, testStart, days))
                                .filter(c -> c / days == s)
                                .toArray();
            Samples samples = new SalesWindows(series, scaled, window, cases);
            double[] ffnLog = ffn.predict(samples), rnnLog = rnn.predict(samples);
            double[] f = new double[n], r = new double[n];
            Arrays.fill(f, Double.NaN);
            Arrays.fill(r, Double.NaN);
            for (int i = 0; i < cases.length; i++) {
                f[cases[i] % days - testStart] = Math.expm1(ffnLog[i]);
                r[cases[i] % days - testStart] = Math.expm1(rnnLog[i]);
            }
            result.add(new ComparisonPlot.Example(String.format(Locale.ROOT,
                    "Filiale/Produktgruppe %s (%s), Verkäufe ab %s - RMSLE FFN %.4f | RNN %.4f", series.name(s),
                    reason[k], series.start()
                                     .plusDays(testStart), ffn.rmsle(samples), rnn.rmsle(samples)),
                    Arrays.copyOfRange(series.sales(s), testStart, days), f, r));
        }
        return result;
    }
    
    /**
     * Ein Trainingslauf.
     *
     * @param result     Verlauf aus dem {@link Trainer}, {@code null} bei instabilem Training.
     * @param valRmsle   RMSLE im Validierungszeitraum nach der letzten Epoche.
     * @param trainCases Anzahl der Trainingsfälle je Epoche.
     */
    private record Run(String name, int window, double learningRate, TrainableNetwork net, Evaluator evaluator,
                       Trainer.TrainResult result, double valRmsle, int trainCases) {
        
        /** Je Epoche {@code {Trainings-Loss, Trainings-RMSLE, Validierungs-Loss, Validierungs-RMSLE}}. */
        double[][] history() {
            double[][] history = new double[result.lossHistory()
                                                  .size()][];
            for (int e = 0; e < history.length; e++) {
                double train = result.lossHistory()
                                     .get(e), val = result.validationHistory()
                                                          .get(e);
                history[e] = new double[]{ train, evaluator.rmsleFromLoss(train), val, evaluator.rmsleFromLoss(val) };
            }
            return history;
        }
        
        /** Reine Trainingszeit je Epoche (ohne Auswertung) in Sekunden. */
        double[] epochSeconds() {
            return result.epochSeconds()
                         .stream()
                         .mapToDouble(Double::doubleValue)
                         .toArray();
        }
        
        double secondsPerEpoch() {
            return Arrays.stream(epochSeconds())
                         .average()
                         .orElse(0.0);
        }
    }
}
