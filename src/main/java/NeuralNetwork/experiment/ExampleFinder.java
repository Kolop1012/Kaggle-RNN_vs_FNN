// NeuralNetwork/ExampleFinder.java
package NeuralNetwork.experiment;

import NeuralNetwork.data.SalesSeries;
import NeuralNetwork.data.SalesWindows;
import NeuralNetwork.data.Samples;
import NeuralNetwork.eval.Evaluator;
import NeuralNetwork.viz.ComparisonPlot;

import java.util.*;
import java.util.Locale;

final class ExampleFinder {
    
    static List<ComparisonPlot.Example> find(SalesSeries series, double[][] scaled,
                                             int testStart, int window,
                                             Evaluator ffn, Evaluator rnn) {
        int days = series.days(), n = days - testStart;
        int weekly = -1, spike = -1, top = -1;
        double bestWeekly = Double.NEGATIVE_INFINITY, bestSpike = Double.NEGATIVE_INFINITY,
                bestTop = Double.NEGATIVE_INFINITY;
        
        for (int s = 0; s < series.count(); s++) {
            double[] v = Arrays.copyOfRange(series.sales(s), testStart, days);
            double mean = Arrays.stream(v).average().orElse(Double.NaN);
            if (Double.isNaN(mean) || mean < 20.0 || n < 15) continue;
            double[] log = Arrays.stream(v).map(Math::log1p).toArray();
            double logMean = Arrays.stream(log).average().orElse(0.0);
            double cov = 0.0, var = 0.0;
            for (int i = 0; i < n; i++) {
                var += (log[i] - logMean) * (log[i] - logMean);
                if (i >= 7) cov += (log[i] - logMean) * (log[i - 7] - logMean);
            }
            double[] sorted = v.clone();
            Arrays.sort(sorted);
            double peak = sorted[n - 1] / (sorted[n / 2] + 1.0);
            if (sorted[0] > 0.0 && var > 0.0 && cov / var > bestWeekly) { bestWeekly = cov / var; weekly = s; }
            if (peak > bestSpike) { bestSpike = peak; spike = s; }
            if (mean > bestTop) { bestTop = mean; top = s; }
        }
        
        List<ComparisonPlot.Example> result = new ArrayList<>();
        Set<Integer> used = new HashSet<>();
        int[] chosen = { weekly, spike, top };
        String[] reason = { "ausgeprägter Wochenverlauf", "größte Verkaufsspitze", "höchster Umsatz" };
        for (int k = 0; k < chosen.length; k++) {
            int s = chosen[k];
            if (s < 0 || !used.add(s)) continue;
            int[] cases = Arrays.stream(series.windows(window, testStart, days))
                                .filter(c -> c / days == s).toArray();
            Samples samples = new SalesWindows(series, scaled, window, cases);
            double[] ffnLog = ffn.predict(samples), rnnLog = rnn.predict(samples);
            double[] f = new double[n], r = new double[n];
            Arrays.fill(f, Double.NaN); Arrays.fill(r, Double.NaN);
            for (int i = 0; i < cases.length; i++) {
                f[cases[i] % days - testStart] = Math.expm1(ffnLog[i]);
                r[cases[i] % days - testStart] = Math.expm1(rnnLog[i]);
            }
            result.add(new ComparisonPlot.Example(
                    String.format(Locale.ROOT,
                            "Filiale/Produktgruppe %s (%s), Verkäufe ab %s - RMSLE FFN %.4f | RNN %.4f",
                            series.name(s), reason[k], series.start().plusDays(testStart),
                            ffn.rmsle(samples), rnn.rmsle(samples)),
                    Arrays.copyOfRange(series.sales(s), testStart, days), f, r));
        }
        return result;
    }
}
