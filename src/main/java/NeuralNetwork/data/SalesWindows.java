package NeuralNetwork.data;

/**
 * Prognosefälle für die Store-Sales-Reihen. Jeder Fall {@code cases[i] = s * days + d}
 * liefert als Eingabe die {@code window} vorangehenden Tage (Skalarverkauf + Kalender)
 * gefolgt vom Kalender des Zieltags {@code d} selbst.
 * <p>
 * Die flache Reihenfolge ist so gewählt, dass sie sowohl für das FFN (linear) als
 * auch für das RNN ({@code T * DAY_FEATURES} Sequenzwerte + {@code CALENDAR} Extras)
 * passt.
 * </p>
 */
public class SalesWindows implements Samples {
    
    /** Merkmale je Tag: ein skalierter Verkaufswert plus {@link SalesSeries#CALENDAR} Kalenderwerte. */
    public static final int DAY_FEATURES = 1 + SalesSeries.CALENDAR;
    
    private final SalesSeries series;
    private final double[][] scaled;
    private final int window;
    private final int[] cases;
    private final int days;
    
    public SalesWindows(SalesSeries series, double[][] scaled, int window, int[] cases) {
        this.series = series;
        this.scaled = scaled;
        this.window = window;
        this.cases = cases;
        this.days = series.days();
    }
    
    /** Eingabelänge für eine Fensterlänge: {@code window} Tage plus Zieltag-Kalender. */
    public static int inputCount(int window) {
        return window * DAY_FEATURES + SalesSeries.CALENDAR;
    }
    
    @Override
    public int size() {
        return cases.length;
    }
    
    @Override
    public double[] input(int i) {
        int s = cases[i] / days;
        int d = cases[i] % days;
        double[] features = new double[inputCount(window)];
        double[] sales = scaled[s];
        int idx = 0;
        for (int t = d - window; t < d; t++) {
            features[idx++] = sales[t];
            System.arraycopy(series.calendar(t), 0, features, idx, SalesSeries.CALENDAR);
            idx += SalesSeries.CALENDAR;
        }
        System.arraycopy(series.calendar(d), 0, features, idx, SalesSeries.CALENDAR);
        return features;
    }
    
    @Override
    public double[] target(int i) {
        int s = cases[i] / days;
        int d = cases[i] % days;
        return new double[]{ scaled[s][d] };
    }
    
    /**
     * Basislinienschätzung "Verkauf wie vor {@code lag} Tagen", skaliert wie das Ziel.
     * Für {@code lag} außerhalb des Beobachtungsfensters wird {@code NaN} geliefert.
     */
    public double[] naive(int i, int lag) {
        int s = cases[i] / days;
        int d = cases[i] % days;
        int t = d - lag;
        return new double[]{ t >= 0 ? scaled[s][t] : Double.NaN };
    }
}
