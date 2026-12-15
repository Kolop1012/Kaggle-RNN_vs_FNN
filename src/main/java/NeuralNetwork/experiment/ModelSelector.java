package NeuralNetwork.experiment;

import NeuralNetwork.config.ComparisonConfig;

import java.util.Comparator;
import java.util.List;
import java.util.stream.IntStream;

/**
 * Rastersuche über Fensterlängen und Lernraten für FFN und RNN auf dem
 * Validierungszeitraum.
 */
final class ModelSelector {
    
    private final ComparisonConfig cfg;
    private final SalesComparison cmp;
    
    ModelSelector(ComparisonConfig cfg, SalesComparison cmp) {
        this.cfg = cfg;
        this.cmp = cmp;
    }
    
    Selection select() {
        int[] windows = cfg.windows();
        double[] rates = cfg.learningRates();
        
        List<Run> runs = IntStream.range(0, windows.length * rates.length * 2)
                                  .parallel()
                                  .mapToObj(i -> cmp.train(i % 2 == 0,
                                          windows[i / 2 / rates.length],
                                          rates[i / 2 % rates.length],
                                          cfg.tuneEpochs()))
                                  .toList();
        
        int bestWindow = windows[0];
        double bestScore = Double.POSITIVE_INFINITY;
        for (int w : windows) {
            double score = best(runs, "FFN", w).valRmsle() + best(runs, "RNN", w).valRmsle();
            if (score < bestScore) {
                bestScore = score;
                bestWindow = w;
            }
        }
        return new Selection(bestWindow,
                best(runs, "FFN", bestWindow).learningRate(),
                best(runs, "RNN", bestWindow).learningRate(),
                runs);
    }
    
    private static Run best(List<Run> runs, String name, int window) {
        return runs.stream()
                   .filter(r -> r.name().equals(name) && r.window() == window)
                   .min(Comparator.comparingDouble(Run::valRmsle))
                   .orElseThrow();
    }
    
    record Selection(int window, double ffnRate, double rnnRate, List<Run> runs) {}
}
