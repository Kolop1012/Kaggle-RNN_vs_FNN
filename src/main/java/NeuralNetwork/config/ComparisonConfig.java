package NeuralNetwork.config;

import NeuralNetwork.data.CsvParser;

import java.nio.file.Path;
import java.time.LocalDate;
import java.time.format.DateTimeParseException;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;

/**
 * Einstellungen des Vergleichs FFN/RNN auf den Store-Sales-Reihen.
 */
public record ComparisonConfig(Path trainCsv, int[] windows, double[] learningRates,
                               int hidden, int epochs, TrainMode mode,
                               int tuneEpochs, int sample,
                               LocalDate valStart, LocalDate testStart, long seed) {
    
    public static final String USAGE = "[dir=data_shop] [mode=" + TrainMode.choices() + "] "
            + "[windows=7,14,28] [lrs=1,0.3,0.1,0.03] [hidden=16] [epochs=10] "
            + "[tuneEpochs=3] [sample=300000] [valStart=2016-08-16] "
            + "[testStart=2017-02-16] [seed=42]";
    
    private static final Map<String, String> DEFAULTS = Map.ofEntries(
            Map.entry("dir", "data_shop"),
            Map.entry("mode", "sgd"),
            Map.entry("windows", "7,14,28"),
            Map.entry("lrs", "1,0.3,0.1,0.03"),
            Map.entry("hidden", "16"),
            Map.entry("epochs", "10"),
            Map.entry("tuneEpochs", "3"),
            Map.entry("sample", "300000"),
            Map.entry("valStart", "2016-08-16"),
            Map.entry("testStart", "2017-02-16"),
            Map.entry("seed", "42"));
    
    public static ComparisonConfig parse(String[] args) {
        Map<String, String> opt = new HashMap<>(DEFAULTS);
        for (String arg : args) {
            String[] kv = arg.split("=", 2);
            if (kv.length != 2 || !opt.containsKey(kv[0]))
                throw new IllegalArgumentException("Unbekanntes Argument: " + arg);
            opt.put(kv[0], kv[1]);
        }
        
        int[] windows = parseIntList(opt.get("windows"), "windows");
        double[] rates = parseDoubleList(opt.get("lrs"), "lrs");
        int epochs = parseInt(opt.get("epochs"), "epochs");
        int tuneEpochs = parseInt(opt.get("tuneEpochs"), "tuneEpochs");
        int hidden = parseInt(opt.get("hidden"), "hidden");
        int sample = parseInt(opt.get("sample"), "sample");
        long seed = Long.parseLong(opt.get("seed"));
        
        if (epochs < 1 || tuneEpochs < 1 || hidden < 1)
            throw new IllegalArgumentException("Epochen und Hidden-Neuronen müssen positiv sein.");
        if (sample < 0)
            throw new IllegalArgumentException("sample darf nicht negativ sein.");
        for (int w : windows) if (w < 1)
            throw new IllegalArgumentException("Fensterlängen müssen positiv sein.");
        for (double r : rates) if (!(r > 0.0) || !Double.isFinite(r))
            throw new IllegalArgumentException("Lernraten müssen positiv sein.");
        
        LocalDate valStart, testStart;
        try {
            valStart = LocalDate.parse(opt.get("valStart"));
            testStart = LocalDate.parse(opt.get("testStart"));
        } catch (DateTimeParseException e) {
            throw new IllegalArgumentException("Datum ungültig (erwartet JJJJ-MM-TT): " + e.getParsedString());
        }
        
        Path trainCsv = CsvParser.validateAndGetPath(Path.of(opt.get("dir"), "train.csv").toString());
        TrainMode mode = TrainMode.parse(opt.get("mode"));
        
        return new ComparisonConfig(trainCsv, windows, rates, hidden, epochs, mode,
                tuneEpochs, sample, valStart, testStart, seed);
    }
    
    private static int parseInt(String s, String name) {
        try { return Integer.parseInt(s); }
        catch (NumberFormatException e) {
            throw new IllegalArgumentException(name + " muss eine Zahl sein: " + s);
        }
    }
    
    private static int[] parseIntList(String s, String name) {
        return Arrays.stream(s.split(",")).mapToInt(v -> parseInt(v.trim(), name)).toArray();
    }
    
    private static double[] parseDoubleList(String s, String name) {
        return Arrays.stream(s.split(",")).mapToDouble(v -> {
            try { return Double.parseDouble(v.trim()); }
            catch (NumberFormatException e) {
                throw new IllegalArgumentException(name + " enthält keine Zahl: " + v);
            }
        }).toArray();
    }
}
