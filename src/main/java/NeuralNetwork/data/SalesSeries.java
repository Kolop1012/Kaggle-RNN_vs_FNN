package NeuralNetwork.data;

import java.io.BufferedReader;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDate;
import java.util.*;

/**
 * Bildet aus train.csv (Store Sales) je Kombination aus Filiale und Produktgruppe eine
 * nach Datum sortierte Tagesreihe. Tage ohne Eintrag sind {@code NaN} und damit von
 * einem erfassten Verkauf von null unterscheidbar; mehrfach vorhandene Tage werden
 * gezählt und wie fehlende Beobachtungen behandelt.
 */
public class SalesSeries {
    
    /** Kalendermerkmale je Tag: Wochentag (One-Hot, 7) sowie Monat als Sinus/Kosinus (2). */
    public static final int CALENDAR = 9;
    
    private final String[] names;
    private final double[][] sales;
    private final double[][] calendar;
    private final LocalDate start;
    private final int duplicates;
    
    private SalesSeries(String[] names, double[][] sales, LocalDate start, int duplicates) {
        this.names = names;
        this.sales = sales;
        this.start = start;
        this.duplicates = duplicates;
        calendar = new double[sales[0].length][CALENDAR];
        for (int d = 0; d < calendar.length; d++) {
            LocalDate date = start.plusDays(d);
            calendar[d][date.getDayOfWeek()
                            .getValue() - 1] = 1.0;
            double angle = 2.0 * Math.PI * (date.getMonthValue() - 1) / 12.0;
            calendar[d][7] = Math.sin(angle);
            calendar[d][8] = Math.cos(angle);
        }
    }
    
    public static SalesSeries load(Path trainCsv) throws IOException {
        Map<String, Integer> seriesIndex = new LinkedHashMap<>();
        Map<String, Integer> dayCache = new HashMap<>();
        int[] rowSeries = new int[1 << 20];
        int[] rowDay = new int[1 << 20];
        double[] rowSales = new double[1 << 20];
        int rows = 0, minDay = Integer.MAX_VALUE, maxDay = Integer.MIN_VALUE;
        
        try (BufferedReader in = Files.newBufferedReader(trainCsv, StandardCharsets.UTF_8)) {
            in.readLine();
            for (String line; (line = in.readLine()) != null; ) {
                if (line.isBlank())
                    continue;
                // id,date,store_nbr,family,sales,onpromotion - family kann Kommas enthalten
                String[] c = line.split(",");
                String family = String.join(",", Arrays.copyOfRange(c, 3, c.length - 2))
                                      .replace("\"", "");
                if (rows == rowDay.length) {
                    rowSeries = Arrays.copyOf(rowSeries, rows * 2);
                    rowDay = Arrays.copyOf(rowDay, rows * 2);
                    rowSales = Arrays.copyOf(rowSales, rows * 2);
                }
                int day = dayCache.computeIfAbsent(c[1], s -> (int) LocalDate.parse(s)
                                                                             .toEpochDay());
                rowSeries[rows] = seriesIndex.computeIfAbsent(c[2] + "/" + family, k -> seriesIndex.size());
                rowDay[rows] = day;
                rowSales[rows++] = Double.parseDouble(c[c.length - 2]);
                minDay = Math.min(minDay, day);
                maxDay = Math.max(maxDay, day);
            }
        }
        if (rows == 0)
            throw new IllegalArgumentException("Die CSV-Datei enthält keine Daten.");
        
        int days = maxDay - minDay + 1;
        double[][] sales = new double[seriesIndex.size()][days];
        boolean[][] seen = new boolean[seriesIndex.size()][days];
        for (double[] s : sales)
            Arrays.fill(s, Double.NaN);
        int duplicates = 0;
        for (int i = 0; i < rows; i++) {
            int s = rowSeries[i], d = rowDay[i] - minDay;
            if (seen[s][d]) {
                duplicates++;
                sales[s][d] = Double.NaN;
            } else {
                seen[s][d] = true;
                sales[s][d] = rowSales[i];
            }
        }
        return new SalesSeries(seriesIndex.keySet()
                                          .toArray(String[]::new), sales, LocalDate.ofEpochDay(minDay), duplicates);
    }
    
    public int count() {
        return sales.length;
    }
    
    public int days() {
        return sales[0].length;
    }
    
    /** Name der Reihe im Format {@code Filiale/Produktgruppe}. */
    public String name(int series) {
        return names[series];
    }
    
    /** Tagesverkäufe einer Reihe, Index = Tage seit {@link #start()}, {@code NaN} = keine Beobachtung. */
    public double[] sales(int series) {
        return sales[series];
    }
    
    public double[] calendar(int day) {
        return calendar[day];
    }
    
    public LocalDate start() {
        return start;
    }
    
    /** Tagesindex eines Datums, begrenzt auf {@code [0, days()]}. */
    public int dayIndex(LocalDate date) {
        return (int) Math.max(0, Math.min(days(), date.toEpochDay() - start.toEpochDay()));
    }
    
    public int duplicates() {
        return duplicates;
    }
    
    /** Anzahl der Tage ohne (eindeutige) Beobachtung über alle Reihen. */
    public long missing() {
        return Arrays.stream(sales)
                     .flatMapToDouble(Arrays::stream)
                     .filter(Double::isNaN)
                     .count();
    }
    
    /** Anzahl der erfassten Tagesverkäufe von null über alle Reihen. */
    public long zeros() {
        return Arrays.stream(sales)
                     .flatMapToDouble(Arrays::stream)
                     .filter(v -> v == 0.0)
                     .count();
    }
    
    /**
     * Alle Prognosefälle mit Zieltag in {@code [fromDay, toDay)}, deren Eingabefenster
     * (die {@code window} Tage davor) und Zieltag lückenlos beobachtet sind.
     *
     * @return Fälle als {@code series * days() + day}.
     */
    public int[] windows(int window, int fromDay, int toDay) {
        int[] result = new int[count() * Math.max(0, toDay - fromDay)];
        int n = 0;
        for (int s = 0; s < count(); s++) {
            int run = 0;
            for (int d = 0; d < toDay; d++) {
                run = Double.isNaN(sales[s][d]) ? 0 : run + 1;
                if (d >= fromDay && run > window)
                    result[n++] = s * days() + d;
            }
        }
        return Arrays.copyOf(result, n);
    }
}
