package NeuralNetwork.config;

import NeuralNetwork.data.CsvParser;
import NeuralNetwork.data.Dataset;
import NeuralNetwork.data.ShopData;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDate;
import java.time.format.DateTimeParseException;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.Set;

/**
 * Konfiguration aus CLI-Argumenten, inkl. One-Hot-Transformation.
 * {@link #comparison()} ist nur für den Vergleich FFN/RNN gesetzt.
 */
public record AppConfig(Dataset dataset, String mode, int epochs, int hiddenNeurons, boolean oneHot,
                        double[] classLabels, ShopData shop, Comparison comparison) {
    
    public static final String COMPARISON_USAGE = "[dir=data_shop] [mode=sgd|momentum|adaptive] [windows=7,14,28] "
            + "[lrs=1,0.3,0.1,0.03] [hidden=16] [epochs=10] [tuneEpochs=3] [sample=300000] "
            + "[valStart=2016-08-16] [testStart=2017-02-16] [seed=42]";
    
    /**
     * Konfiguration für den Vergleich FFN/RNN aus Argumenten der Form {@code name=wert}.
     * {@link #dataset()} bleibt leer, da die Verkaufsreihen direkt aus {@code dir} gelesen werden.
     */
    public static AppConfig parseComparison(String[] args) {
        Map<String, String> opt = new HashMap<>(
                Map.of("dir", "data_shop", "windows", "7,14,28", "lrs", "1,0.3,0.1,0.03", "hidden", "16", "epochs",
                        "10", "tuneEpochs", "3", "sample", "300000", "valStart", "2016-08-16", "testStart",
                        "2017-02-16", "seed", "42"));
        opt.put("mode", "sgd");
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
        int hidden = Integer.parseInt(opt.get("hidden")), sample = Integer.parseInt(opt.get("sample"));
        if (epochs < 1 || tuneEpochs < 1 || hidden < 1 || sample < 0 || Arrays.stream(windows)
                                                                              .anyMatch(w -> w < 1))
            throw new IllegalArgumentException("Epochen, Hidden-Neuronen und Fensterlängen müssen positiv sein.");
        if (Arrays.stream(rates)
                  .anyMatch(r -> !(r > 0.0) || !Double.isFinite(r)))
            throw new IllegalArgumentException("Lernraten müssen positiv sein.");
        LocalDate valStart, testStart;
        try {
            valStart = LocalDate.parse(opt.get("valStart"));
            testStart = LocalDate.parse(opt.get("testStart"));
        } catch (DateTimeParseException e) {
            throw new IllegalArgumentException("Datum ungültig (erwartet JJJJ-MM-TT): " + e.getParsedString());
        }
        return new AppConfig(null, validMode(opt.get("mode")), epochs, hidden, false, null, null,
                new Comparison(CsvParser.validateAndGetPath(Path.of(opt.get("dir"), "train.csv")
                                                                .toString()), windows, rates, tuneEpochs, sample,
                        valStart, testStart, Long.parseLong(opt.get("seed"))));
    }
    
    private static String validMode(String mode) {
        if (!Set.of("sgd", "momentum", "adaptive")
                .contains(mode)) {
            throw new IllegalArgumentException("Unbekannter Modus: " + mode);
        }
        return mode;
    }
    
    public static AppConfig parse(String[] args) throws IOException {
        if (args.length > 6)
            throw new IllegalArgumentException("Zu viele Argumente.");
        
        ShopData shop = args.length > 0 && Files.isDirectory(Path.of(args[0])) ? new ShopData(Path.of(args[0])) : null;
        double[][] data = shop != null ? shop.rows("train.csv") : CsvParser.parse(
                CsvParser.validateAndGetPath(args.length > 0 ? args[0] : "datasets/xor.csv"));
        
        String mode = validMode(args.length > 1 ? args[1] : "sgd");
        
        int epochs = args.length > 2 ? Integer.parseInt(args[2]) : 10000;
        if (epochs < 1)
            throw new IllegalArgumentException("Epochenzahl muss positiv sein.");
        
        int[] outRange = parseOutputRange(args.length > 3 ? args[3] : null, data[0].length);
        
        boolean oneHot = args.length > 5 && "one-hot".equalsIgnoreCase(args[5]);
        double[] labels = null;
        if (oneHot) {
            CsvParser.OneHotResult r = CsvParser.toOneHot(data, outRange[0]);
            data = r.data();
            labels = r.classLabels();
            outRange = new int[]{ data[0].length - labels.length, data[0].length - 1 };
        }
        
        int hidden = args.length > 4 ? Integer.parseInt(args[4]) : 4;
        if (hidden < 1)
            throw new IllegalArgumentException("Mindestens ein Hidden-Neuron.");
        
        return new AppConfig(new Dataset(data, outRange), mode, epochs, hidden, oneHot, labels, shop, null);
    }
    
    /**
     * Einstellungen des Vergleichs FFN/RNN auf den Verkaufsreihen.
     *
     * @param trainCsv      Pfad der train.csv des Store-Sales-Datensatzes.
     * @param windows       Kandidaten für die gemeinsame Länge des Eingabefensters in Tagen.
     * @param learningRates Kandidaten für die Lernrate je Netz.
     * @param tuneEpochs    Epochen je Lauf der Modellwahl.
     * @param sample        Anzahl zufällig gezogener Trainingsfälle, {@code 0} = alle.
     * @param valStart      Erster Tag des Validierungszeitraums.
     * @param testStart     Erster Tag des Testzeitraums.
     * @param seed          Seed für Gewichte, Stichprobe und Reihenfolge der Muster.
     */
    public record Comparison(Path trainCsv, int[] windows, double[] learningRates, int tuneEpochs, int sample,
                             LocalDate valStart, LocalDate testStart, long seed) {
    }
    
    private static int[] parseOutputRange(String spec, int cols) {
        if (spec == null)
            return new int[]{ cols - 1, cols - 1 };
        if (!spec.matches("\\d+-\\d+")) {
            throw new IllegalArgumentException("Output-Spalten ungültig: '" + spec + "'");
        }
        String[] p = spec.split("-");
        int min = Integer.parseInt(p[0]), max = Integer.parseInt(p[1]);
        if (min < 0 || max >= cols || min > max) {
            throw new IllegalArgumentException("Output-Spalten außerhalb 0-" + (cols - 1));
        }
        if (max - min + 1 >= cols) {
            throw new IllegalArgumentException("Mindestens eine Input-Spalte benötigt.");
        }
        return new int[]{ min, max };
    }
}
