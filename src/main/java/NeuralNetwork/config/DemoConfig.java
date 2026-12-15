package NeuralNetwork.config;

import NeuralNetwork.data.CsvParser;
import NeuralNetwork.data.Dataset;
import NeuralNetwork.data.ShopData;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * Konfiguration für die Demo (XOR / ShopData-Einzelvorhersage).
 */
public record DemoConfig(Dataset dataset, TrainMode mode, int epochs, int hiddenNeurons,
                         boolean oneHot, double[] classLabels, ShopData shop) {
    
    public static final String USAGE = "[CSV] [" + TrainMode.choices() + "] [Epochen] "
            + "[min-max] [hidden] [one-hot]";
    public static final String DEFAULT_CSV = "datasets/xor.csv";
    public static final int DEFAULT_EPOCHS = 10000;
    public static final int DEFAULT_HIDDEN = 4;
    
    public static DemoConfig parse(String[] args) throws IOException {
        if (args.length > 6)
            throw new IllegalArgumentException("Zu viele Argumente.");
        
        Path csvPath = args.length > 0 ? Path.of(args[0]) : Path.of(DEFAULT_CSV);
        boolean isShopDir = Files.isDirectory(csvPath);
        ShopData shop = isShopDir ? new ShopData(csvPath) : null;
        double[][] data = isShopDir
                ? shop.rows("train.csv")
                : CsvParser.parse(CsvParser.validateAndGetPath(csvPath.toString()));
        
        TrainMode mode = args.length > 1 ? TrainMode.parse(args[1]) : TrainMode.SGD;
        int epochs = args.length > 2 ? parsePositive(args[2], "Epochen") : DEFAULT_EPOCHS;
        int[] outRange = parseOutputRange(args.length > 3 ? args[3] : null, data[0].length);
        
        boolean oneHot = args.length > 5 && "one-hot".equalsIgnoreCase(args[5]);
        double[] labels = null;
        if (oneHot) {
            CsvParser.OneHotResult r = CsvParser.toOneHot(data, outRange[0]);
            data = r.data();
            labels = r.classLabels();
            outRange = new int[]{ data[0].length - labels.length, data[0].length - 1 };
        }
        
        int hidden = args.length > 4 ? parsePositive(args[4], "Hidden-Neuronen") : DEFAULT_HIDDEN;
        return new DemoConfig(new Dataset(data, outRange), mode, epochs, hidden, oneHot, labels, shop);
    }
    
    private static int parsePositive(String s, String name) {
        int v = Integer.parseInt(s);
        if (v < 1) throw new IllegalArgumentException(name + " müssen positiv sein.");
        return v;
    }
    
    private static int[] parseOutputRange(String spec, int cols) {
        if (spec == null) return new int[]{ cols - 1, cols - 1 };
        if (!spec.matches("\\d+-\\d+"))
            throw new IllegalArgumentException("Output-Spalten ungültig: '" + spec + "'");
        String[] p = spec.split("-");
        int min = Integer.parseInt(p[0]), max = Integer.parseInt(p[1]);
        if (min < 0 || max >= cols || min > max)
            throw new IllegalArgumentException("Output-Spalten außerhalb 0-" + (cols - 1));
        if (max - min + 1 >= cols)
            throw new IllegalArgumentException("Mindestens eine Input-Spalte benötigt.");
        return new int[]{ min, max };
    }
}
