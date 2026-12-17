package NeuralNetwork;

import NeuralNetwork.config.ComparisonConfig;
import NeuralNetwork.experiment.SalesComparison;

import java.io.IOException;

/**
 * Einziger Einstiegspunkt für den FFN/RNN-Vergleich.
 */
public class Main {
    
    public static void main(String[] args) {
        // Muss vor dem ersten AWT-Zugriff gesetzt sein
        System.setProperty("java.awt.headless", "true");
        
        try {
            SalesComparison.run(ComparisonConfig.parse(args));
        } catch (IllegalArgumentException | IOException e) {
            System.err.println("Fehler: " + e.getMessage());
            System.err.print(usage());
            System.exit(1);
        }
    }
    
    private static String usage() {
        return "Aufruf: NeuralNetwork.Main " + ComparisonConfig.USAGE + "\n";
    }
}
