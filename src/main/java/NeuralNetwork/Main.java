package NeuralNetwork;

import NeuralNetwork.config.ComparisonConfig;
import NeuralNetwork.config.DemoConfig;
import NeuralNetwork.experiment.Demo;
import NeuralNetwork.experiment.SalesComparison;

import java.io.IOException;
import java.util.Arrays;

/**
 * Einziger Einstiegspunkt. Erster Parameter wählt den Modus:
 * <ul>
 *   <li>{@code demo}    – XOR/ShopData-Demo, siehe {@link DemoConfig#USAGE}</li>
 *   <li>{@code compare} – FFN/RNN-Vergleich, siehe {@link ComparisonConfig#USAGE}</li>
 * </ul>
 */
public class Main {
    
     static void main(String[] args) {
        // Muss vor dem ersten AWT-Zugriff gesetzt sein
        System.setProperty("java.awt.headless", "true");
        
        String mode = args.length == 0 ? "" : args[0];
        String[] rest = args.length <= 1 ? new String[0] : Arrays.copyOfRange(args, 1, args.length);
        try {
            switch (mode) {
                case "demo"    -> Demo.run(DemoConfig.parse(rest));
                case "compare" -> SalesComparison.run(ComparisonConfig.parse(rest));
                default        -> throw new IllegalArgumentException("Modus fehlt oder unbekannt: '" + mode + "'");
            }
        } catch (IllegalArgumentException | IOException e) {
            System.err.println("Fehler: " + e.getMessage());
            System.err.print(usage());
            System.exit(1);
        }
    }
    
    private static String usage() {
        return "Aufruf: NeuralNetwork.Main <modus> [optionen]\n"
                + "  demo    " + DemoConfig.USAGE + "\n"
                + "  compare " + ComparisonConfig.USAGE + "\n";
    }
}
