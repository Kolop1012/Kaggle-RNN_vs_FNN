package NeuralNetwork.experiment;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * Gemeinsamer Ausgabeordner für alle erzeugten Dateien (CSV, PNG).
 * Wird bei Bedarf angelegt.
 */
public final class Outputs {
    
    /** Zielordner, relativ zum Arbeitsverzeichnis. */
    public static final Path DIR = Path.of("output");
    
    private Outputs() {}
    
    /** Pfad einer Ausgabedatei; legt {@link #DIR} bei Bedarf an. */
    public static Path file(String name) throws IOException {
        Files.createDirectories(DIR);
        return DIR.resolve(name);
    }
}
