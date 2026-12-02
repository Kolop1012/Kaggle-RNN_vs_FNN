package NeuralNetwork;

import NeuralNetwork.data.SalesSeries;
import NeuralNetwork.model.ActivationFunction;
import NeuralNetwork.model.FFNeuralNetwork;
import NeuralNetwork.model.RecurrentNeuralNetwork;
import NeuralNetwork.viz.ComparisonPlot;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDate;
import java.util.*;
import java.util.stream.IntStream;

/**
 * Vergleicht ein FFN und ein RNN (BPTT) bei der Ein-Tages-Prognose der Store-Sales-Reihen.
 * <p>
 * Beide Netze sehen je Prognose dieselben Informationen: die Tagesverkäufe und
 * Kalendermerkmale eines festen Zeitfensters sowie die Kalendermerkmale des Zieltags.
 * Aufteilung nach Datum in Training, Validierung (Wahl von Fensterlänge und Lernrate)
 * und Test; Skalierung ausschließlich aus dem Trainingszeitraum.
 * </p>
 */
public class SalesComparison {
    
    private static final int DAY_FEATURES = 1 + SalesSeries.CALENDAR;
    
    private final SalesSeries series;
    private final double[][] scaled;
    private final double scale;
    private final int hidden;
    private final long seed;
    
    private SalesComparison(SalesSeries series, int trainEnd, int hidden, long seed) {
        this.series = series;
        this.hidden = hidden;
        this.seed = seed;
        // Skalierung von log1p(sales) auf [0, 1] - Kennwert nur aus dem Trainingszeitraum
        double max = 0.0;
        for (int s = 0; s < series.count(); s++) {
            for (int d = 0; d < trainEnd; d++) {
                if (!Double.isNaN(series.sales(s)[d]))
                    max = Math.max(max, Math.log1p(series.sales(s)[d]));
            }
        }
        if (max == 0.0)
            throw new IllegalArgumentException("Der Trainingszeitraum enthält keine Verkäufe.");
        scale = max;
        scaled = new double[series.count()][series.days()];
        for (int s = 0; s < series.count(); s++) {
            for (int d = 0; d < series.days(); d++)
                scaled[s][d] = Math.log1p(series.sales(s)[d]) / scale;
        }
    }
    
    static void main(String[] args) {
        System.setProperty("java.awt.headless", "true");
        try {
            run(args);
        } catch (IllegalArgumentException | IOException e) {
            System.err.println("Fehler: " + e.getMessage());
            System.err.println("Aufruf: NeuralNetwork.SalesComparison [dir=data_shop] [windows=7,14,28] "
                    + "[lrs=1,0.3,0.1,0.03] [hidden=16] [epochs=10] [tuneEpochs=3] [sample=300000] "
                    + "[valStart=2016-08-16] [testStart=2017-02-16] [seed=42]");
            System.exit(1);
        }
    }
    
    private static void run(String[] args) throws IOException {
        Map<String, String> opt = new HashMap<>(
                Map.of("dir", "data_shop", "windows", "7,14,28", "lrs", "1,0.3,0.1,0.03", "hidden", "16", "epochs",
                        "10", "tuneEpochs", "3", "sample", "300000", "valStart", "2016-08-16", "testStart",
                        "2017-02-16", "seed", "42"));
        for (String arg : args) {
            String[] kv = arg.split("=", 2);
            if (kv.length != 2 || !opt.containsKey(kv[0]))
                throw new IllegalArgumentException("Unbekanntes Argument: " + arg);
            opt.put(kv[0], kv[1]);
        }
        int[] windows = Arrays.stream(opt.get("windows")
                                         .split(","))
                              .mapToInt(Integer::parseInt)
                              .toArray();
        double[] rates = Arrays.stream(opt.get("lrs")
                                          .split(","))
                               .mapToDouble(Double::parseDouble)
                               .toArray();
        int epochs = Integer.parseInt(opt.get("epochs")), tuneEpochs = Integer.parseInt(opt.get("tuneEpochs"));
        int sample = Integer.parseInt(opt.get("sample"));
        if (epochs < 1 || tuneEpochs < 1 || Arrays.stream(windows)
                                                  .anyMatch(w -> w < 1))
            throw new IllegalArgumentException("Epochen und Fensterlängen müssen positiv sein.");
        
        checkGradients();
        
        SalesSeries series = SalesSeries.load(Path.of(opt.get("dir"), "train.csv"));
        int valStart = series.dayIndex(LocalDate.parse(opt.get("valStart")));
        int testStart = series.dayIndex(LocalDate.parse(opt.get("testStart")));
        if (valStart <= 0 || valStart >= testStart || testStart >= series.days())
            throw new IllegalArgumentException("valStart und testStart müssen aufsteigend im Datenzeitraum liegen.");
        System.out.printf(Locale.ROOT,
                "Reihen: %d (Filiale x Produktgruppe) | Zeitraum: %s bis %s (%d Tage)%n" + "Doppelte Einträge: %d | "
                        + "fehlende Beobachtungen: %d | erfasste Nullverkäufe: %d%n"
                        + "Training bis %s | Validierung bis %s | Test bis %s%n", series.count(), series.start(),
                series.start()
                      .plusDays(series.days() - 1), series.days(), series.duplicates(), series.missing(),
                series.zeros(), series.start()
                                      .plusDays(valStart - 1), series.start()
                                                                     .plusDays(testStart - 1), series.start()
                                                                                                     .plusDays(
                                                                                                             series.days() - 1));
        
        SalesComparison cmp = new SalesComparison(series, valStart, Integer.parseInt(opt.get("hidden")),
                Long.parseLong(opt.get("seed")));
        
        // 1. Modellwahl auf dem Validierungszeitraum: gleiches Raster für beide Netze
        List<Run> tuning = IntStream.range(0, windows.length * rates.length * 2)
                                    .parallel()
                                    .mapToObj(i -> cmp.train(i % 2 == 0, windows[i / 2 / rates.length],
                                            rates[i / 2 % rates.length], valStart, testStart, sample, tuneEpochs,
                                            false))
                                    .toList();
        StringBuilder tuningCsv = new StringBuilder("model,window,learning_rate,val_loss,val_rmsle\n");
        System.out.println("Modellwahl (" + tuneEpochs + " Epochen) - RMSLE im Validierungszeitraum:");
        for (Run r : tuning) {
            System.out.printf(Locale.ROOT, "  %s | Fenster %2d | lr %-6s | RMSLE %.5f%n", r.name(), r.window(),
                    r.learningRate(), r.valRmsle());
            tuningCsv.append(String.format(Locale.ROOT, "%s,%d,%s,%.6f,%.6f%n", r.name(), r.window(),
                    r.learningRate(), r.history()[tuneEpochs - 1][2], r.valRmsle()));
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
                                    .mapToObj(
                                            i -> cmp.train(i == 0, w, i == 0 ? ffnRate : rnnRate, valStart, testStart,
                                                    sample, epochs, true))
                                    .toList();
        Run ffn = finals.get(0), rnn = finals.get(1);
        StringBuilder historyCsv = new StringBuilder(
                "epoch,ffn_train_loss,ffn_train_rmsle,ffn_val_loss,ffn_val_rmsle,rnn_train_loss,rnn_train_rmsle,"
                        + "rnn_val_loss,rnn_val_rmsle,ffn_train_seconds,rnn_train_seconds\n");
        System.out.println("Epoche | FFN: Loss Train/Val, RMSLE Train/Val | RNN: Loss Train/Val, RMSLE Train/Val");
        for (int e = 0; e < epochs; e++) {
            double[] f = ffn.history()[e], r = rnn.history()[e];
            System.out.printf(Locale.ROOT, "%6d | %.6f %.6f %.5f %.5f | %.6f %.6f %.5f %.5f%n", e + 1, f[0], f[2],
                    f[1], f[3], r[0], r[2], r[1], r[3]);
            historyCsv.append(
                    String.format(Locale.ROOT, "%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.3f,%.3f%n", e + 1, f[0],
                            f[1], f[2], f[3], r[0], r[1], r[2], r[3], ffn.epochSeconds()[e], rnn.epochSeconds()[e]));
        }
        Files.writeString(Path.of("training_history.csv"), historyCsv);
        
        // 3. Test: Ein-Tages-Prognosen mit festen Gewichten auf denselben Testfällen
        int[] test = series.windows(window, testStart, series.days());
        long started = System.nanoTime();
        double ffnTest = cmp.metrics(ffn.model(), test)[1];
        double ffnMicros = (System.nanoTime() - started) / 1e3 / test.length;
        started = System.nanoTime();
        double rnnTest = cmp.metrics(rnn.model(), test)[1];
        double rnnMicros = (System.nanoTime() - started) / 1e3 / test.length;
        System.out.printf(Locale.ROOT, "Test (%d Fälle) | RMSLE FFN %.5f | RMSLE RNN %.5f%n", test.length, ffnTest,
                rnnTest);
        
        // 4. Rechenaufwand: Modellgröße, Trainingszeit je Epoche, Durchsatz und Zeit je Prognose
        StringBuilder performanceCsv = new StringBuilder(
                "model,parameters,train_seconds_per_epoch,train_cases_per_second,prediction_microseconds,"
                        + "test_rmsle\n");
        double[] micros = { ffnMicros, rnnMicros }, testRmsle = { ffnTest, rnnTest };
        for (int i = 0; i < 2; i++) {
            Run r = finals.get(i);
            double throughput = r.trainCases() / r.secondsPerEpoch();
            System.out.printf(Locale.ROOT,
                    "Aufwand %s | %d Gewichte | Training %.2f s je Epoche (%.0f Fälle/s) | Prognose %.2f µs%n",
                    r.name(), r.model()
                               .parameters(), r.secondsPerEpoch(), throughput, micros[i]);
            performanceCsv.append(
                    String.format(Locale.ROOT, "%s,%d,%.3f,%.0f,%.3f,%.5f%n", r.name(), r.model()
                                                                                         .parameters(),
                            r.secondsPerEpoch(), throughput, micros[i], testRmsle[i]));
        }
        Files.writeString(Path.of("performance.csv"), performanceCsv);
        ComparisonPlot.Performance performance = new ComparisonPlot.Performance(ffn.epochSeconds(),
                rnn.epochSeconds(), List.of(new ComparisonPlot.Bar("Gewichte", ffn.model()
                                                                                .parameters(), rnn.model()
                                                                                                  .parameters(),
                        "%.0f"),
                new ComparisonPlot.Bar("Training je Epoche in s", ffn.secondsPerEpoch(), rnn.secondsPerEpoch(),
                        "%.2f"), new ComparisonPlot.Bar("Zeit je Prognose in µs", ffnMicros, rnnMicros, "%.2f")));
        System.out.printf(Locale.ROOT, "Einordnung | RMSLE Vortageswert %.5f%s%n", cmp.naive(test, 1),
                window >= 7 ? String.format(Locale.ROOT, " | RMSLE Wert der Vorwoche %.5f", cmp.naive(test, 7)) : "");
        
        try {
            ComparisonPlot.save("vergleich_ffn_rnn.png",
                    String.format(Locale.ROOT, "Test-RMSLE: FFN %.4f | RNN %.4f (Fenster %d Tage, %d Testfälle)",
                            ffnTest, rnnTest, window, test.length), ffn.history(), rnn.history(), performance,
                    cmp.examples(ffn.model(), rnn.model(), window, testStart));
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
     * Beide Netze erhalten dieselbe Stichprobe an Trainingsfällen in derselben Reihenfolge.
     *
     * @param sample Anzahl zufällig gezogener Trainingsfälle, {@code 0} = alle.
     */
    private Run train(boolean ffn, int window, double learningRate, int valStart, int testStart, int sample,
                      int epochs, boolean trainMetrics) {
        int[] train = series.windows(window, 0, valStart);
        int[] val = series.windows(window, valStart, testStart);
        if (train.length == 0 || val.length == 0)
            throw new IllegalArgumentException("Keine lückenlosen Fenster der Länge " + window + " vorhanden.");
        shuffle(train, new Random(seed));
        if (sample > 0 && sample < train.length)
            train = Arrays.copyOf(train, sample);
        
        Model model = ffn ? new FeedForwardModel(window) : new RecurrentModel(window);
        double[][] history = new double[epochs][4];
        double[] seconds = new double[epochs];
        for (double[] h : history)
            Arrays.fill(h, Double.NaN);
        try {
            for (int epoch = 0; epoch < epochs; epoch++) {
                shuffle(train, new Random(seed + epoch + 1));
                long started = System.nanoTime();
                for (int c : train)
                    model.learn(c / series.days(), c % series.days(), learningRate);
                seconds[epoch] = (System.nanoTime() - started) / 1e9;
                double[] v = metrics(model, val);
                double[] t = trainMetrics ? metrics(model, train) : new double[]{ Double.NaN, Double.NaN };
                history[epoch] = new double[]{ t[0], t[1], v[0], v[1] };
                if (!Double.isFinite(v[0]))
                    break;
            }
        } catch (IllegalArgumentException diverged) {
            // Training instabil - der Lauf zählt mit unendlichem Fehler
        }
        double valRmsle = history[epochs - 1][3];
        return new Run(ffn ? "FFN" : "RNN", window, learningRate, model, history,
                Double.isFinite(valRmsle) ? valRmsle : Double.POSITIVE_INFINITY, seconds, train.length);
    }
    
    private static void shuffle(int[] values, Random random) {
        for (int i = values.length - 1; i > 0; i--) {
            int j = random.nextInt(i + 1);
            int tmp = values[i];
            values[i] = values[j];
            values[j] = tmp;
        }
    }
    
    /**
     * @return {@code {Loss, RMSLE}}: mittlerer halber quadratischer Fehler der skalierten
     * Ausgabe sowie RMSLE in Verkaufseinheiten.
     */
    private double[] metrics(Model model, int[] cases) {
        double squared = 0.0;
        for (int c : cases) {
            int s = c / series.days(), d = c % series.days();
            double error = model.predict(s, d) - scaled[s][d];
            squared += error * error;
        }
        double mean = squared / cases.length;
        return new double[]{ 0.5 * mean, scale * Math.sqrt(mean) };
    }
    
    /** RMSLE der Prognose "Verkauf wie vor {@code lag} Tagen" auf den übergebenen Fällen. */
    private double naive(int[] cases, int lag) {
        double squared = 0.0;
        for (int c : cases) {
            int s = c / series.days(), d = c % series.days();
            double error = scale * (scaled[s][d - lag] - scaled[s][d]);
            squared += error * error;
        }
        return Math.sqrt(squared / cases.length);
    }
    
    /**
     * Wählt lückenlose Reihen des Testzeitraums aus: den ausgeprägtesten Wochenverlauf,
     * die größte einzelne Verkaufsspitze und den höchsten Umsatz.
     */
    private List<ComparisonPlot.Example> examples(Model ffn, Model rnn, int window, int testStart) {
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
            double[] actual = Arrays.copyOfRange(series.sales(s), testStart, days);
            double[] f = new double[n], r = new double[n];
            double fError = 0.0, rError = 0.0;
            int cases = 0;
            for (int i = 0; i < n; i++) {
                int d = testStart + i;
                boolean complete = d >= window;
                for (int t = d - window; complete && t <= d; t++)
                    complete = !Double.isNaN(scaled[s][t]);
                f[i] = r[i] = Double.NaN;
                if (!complete)
                    continue;
                double fOut = ffn.predict(s, d), rOut = rnn.predict(s, d);
                f[i] = Math.expm1(fOut * scale);
                r[i] = Math.expm1(rOut * scale);
                fError += Math.pow(scale * (fOut - scaled[s][d]), 2);
                rError += Math.pow(scale * (rOut - scaled[s][d]), 2);
                cases++;
            }
            result.add(new ComparisonPlot.Example(
                    String.format(Locale.ROOT, "Filiale/Produktgruppe %s (%s), Verkäufe ab %s - RMSLE FFN %.4f | RNN %.4f",
                            series.name(s), reason[k], series.start()
                                                             .plusDays(testStart), Math.sqrt(fError / cases),
                            Math.sqrt(rError / cases)), actual, f, r));
        }
        return result;
    }
    
    /**
     * Prognose des skalierten {@code log1p(sales)} für Reihe {@code s} am Tag {@code d}
     * aus den {@code window} Tagen davor und den Kalendermerkmalen des Zieltags.
     */
    private interface Model {
        double predict(int s, int d);
        
        /** Anzahl der lernbaren Gewichte einschließlich Bias. */
        int parameters();
        
        void learn(int s, int d, double learningRate);
    }
    
    /** FFN: alle Tagesmerkmale des Fensters in zeitlicher Reihenfolge als ein Vektor. */
    private final class FeedForwardModel implements Model {
        private final int window;
        private final double[] input;
        private final FFNeuralNetwork net;
        
        FeedForwardModel(int window) {
            this.window = window;
            input = new double[window * DAY_FEATURES + SalesSeries.CALENDAR];
            net = new FFNeuralNetwork(new int[]{ input.length, hidden, 1 }, ActivationFunction.SIGMOID, seed);
        }
        
        @Override
        public double predict(int s, int d) {
            for (int t = 0; t < window; t++) {
                input[t * DAY_FEATURES] = scaled[s][d - window + t];
                System.arraycopy(series.calendar(d - window + t), 0, input, t * DAY_FEATURES + 1,
                        SalesSeries.CALENDAR);
            }
            System.arraycopy(series.calendar(d), 0, input, window * DAY_FEATURES, SalesSeries.CALENDAR);
            return net.feedForward(input)[0];
        }
        
        @Override
        public int parameters() {
            return (input.length + 1) * hidden + hidden + 1;
        }
        
        @Override
        public void learn(int s, int d, double learningRate) {
            predict(s, d);
            net.train(learningRate, new double[]{ scaled[s][d] });
        }
    }
    
    /** RNN: Tagesmerkmale als Sequenz, Prognose aus letztem Zustand und Kalendermerkmalen des Zieltags. */
    private final class RecurrentModel implements Model {
        private final double[][] sequence;
        private final RecurrentNeuralNetwork net;
        
        RecurrentModel(int window) {
            sequence = new double[window][DAY_FEATURES];
            net = new RecurrentNeuralNetwork(DAY_FEATURES, hidden, SalesSeries.CALENDAR, ActivationFunction.TANH,
                    ActivationFunction.SIGMOID, seed);
        }
        
        @Override
        public double predict(int s, int d) {
            int window = sequence.length;
            for (int t = 0; t < window; t++) {
                sequence[t][0] = scaled[s][d - window + t];
                System.arraycopy(series.calendar(d - window + t), 0, sequence[t], 1, SalesSeries.CALENDAR);
            }
            return net.feedForward(sequence, series.calendar(d));
        }
        
        @Override
        public int parameters() {
            return (DAY_FEATURES + 1) * hidden + hidden * hidden + hidden + SalesSeries.CALENDAR + 1;
        }
        
        @Override
        public void learn(int s, int d, double learningRate) {
            predict(s, d);
            net.train(learningRate, scaled[s][d]);
        }
    }
    
    /**
     * @param epochSeconds Reine Trainingszeit je Epoche (ohne Auswertung) in Sekunden.
     * @param trainCases   Anzahl der Trainingsfälle je Epoche.
     */
    private record Run(String name, int window, double learningRate, Model model, double[][] history,
                       double valRmsle, double[] epochSeconds, int trainCases) {
        
        double secondsPerEpoch() {
            return Arrays.stream(epochSeconds)
                         .average()
                         .orElse(0.0);
        }
    }
}
