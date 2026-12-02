package NeuralNetwork.data;

import java.io.BufferedReader;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDate;
import java.util.*;

/**
 * Lädt die Store-Sales-Daten (Kaggle) und verknüpft train/test mit stores, oil und
 * holidays_events zu rein numerischen Zeilen.
 * <p>
 * Spalten: Jahr, Monat, Tag, Wochentag, store_nbr, family, onpromotion, city, state,
 * type, cluster, Ölpreis, Feiertagstyp - danach {@code log1p(sales)} (train) bzw. die id (test).
 * </p>
 */
public class ShopData {
    
    public static final int FEATURES = 13;
    
    private final Path dir;
    private final Map<String, double[]> stores = new HashMap<>();
    private final Map<String, String[]> storeLocation = new HashMap<>();
    private final TreeMap<LocalDate, Double> oil = new TreeMap<>();
    private final Map<String, List<String[]>> holidays = new HashMap<>();
    private final Map<String, double[]> dates = new HashMap<>();
    private final Map<String, Double> categories = new HashMap<>();
    private final int[] categoryCount = new int[1];
    
    public ShopData(Path dir) throws IOException {
        this.dir = dir;
        for (String[] c : read("stores.csv")) {
            stores.put(c[0], new double[]{ Double.parseDouble(c[0]), category("city", c[1]), category("state", c[2]),
                    category("type", c[3]), Double.parseDouble(c[4]) });
            storeLocation.put(c[0], new String[]{ c[1], c[2] });
        }
        for (String[] c : read("oil.csv")) {
            if (c.length > 1 && !c[1].isEmpty())
                oil.put(LocalDate.parse(c[0]), Double.parseDouble(c[1]));
        }
        for (String[] c : read("holidays_events.csv")) {
            if (!"True".equals(c[c.length - 1]))
                holidays.computeIfAbsent(c[0], k -> new ArrayList<>())
                        .add(c);
        }
    }
    
    /**
     * @param file {@code train.csv} oder {@code test.csv}
     */
    public double[][] rows(String file) throws IOException {
        List<double[]> rows = new ArrayList<>();
        try (BufferedReader in = Files.newBufferedReader(dir.resolve(file), StandardCharsets.UTF_8)) {
            boolean train = in.readLine()
                              .contains("sales");
            for (String line; (line = in.readLine()) != null; ) {
                if (line.isBlank())
                    continue;
                String[] c = line.split(",");
                double[] date = dates.computeIfAbsent(c[1], this::dateFeatures);
                double[] store = stores.get(c[2]);
                double[] row = new double[FEATURES + 1];
                System.arraycopy(date, 0, row, 0, 4);
                row[4] = store[0];
                row[5] = category("family", c[3]);
                row[6] = Double.parseDouble(c[c.length - 1]);
                System.arraycopy(store, 1, row, 7, 4);
                row[11] = date[4];
                row[12] = holiday(c[1], c[2]);
                row[13] = train ? Math.log1p(Double.parseDouble(c[c.length - 2])) : Double.parseDouble(c[0]);
                rows.add(row);
            }
        }
        return rows.toArray(double[][]::new);
    }
    
    private double[] dateFeatures(String s) {
        LocalDate d = LocalDate.parse(s);
        Map.Entry<LocalDate, Double> price = oil.floorEntry(d);
        if (price == null)
            price = oil.firstEntry();
        return new double[]{ d.getYear(), d.getMonthValue(), d.getDayOfMonth(), d.getDayOfWeek()
                                                                                 .getValue(), price.getValue() };
    }
    
    /**
     * Typ des für die Filiale gültigen Feiertags (national, im Bundesstaat oder in der Stadt), sonst 0.
     */
    private double holiday(String date, String store) {
        List<String[]> events = holidays.get(date);
        if (events == null)
            return 0.0;
        String[] location = storeLocation.get(store);
        for (String[] e : events) {
            if (e[2].equals("National") || e[3].equals(location[0]) || e[3].equals(location[1]))
                return category("holiday", e[1]);
        }
        return 0.0;
    }
    
    /**
     * Nummeriert kategoriale Ausprägungen fortlaufend (über alle Spalten) in Reihenfolge ihres Auftretens ab 1.
     */
    private double category(String column, String value) {
        return categories.computeIfAbsent(column + "/" + value, k -> (double) ++categoryCount[0]);
    }
    
    private List<String[]> read(String file) throws IOException {
        return Files.readAllLines(dir.resolve(file), StandardCharsets.UTF_8)
                    .stream()
                    .skip(1)
                    .filter(l -> !l.isBlank())
                    .map(l -> l.split(","))
                    .toList();
    }
}
