package NeuralNetwork;

import NeuralNetwork.data.CsvParser;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class CsvParserTest {
    
    private static final double EPS = 1e-9;
    
    @Test
    void parsesBomCommentsAndSemicolon(@TempDir Path tempDir) throws IOException {
        Path file = tempDir.resolve("sample.csv");
        Files.writeString(file, "\uFEFF# Header-Kommentar\na;b;c\n\n1.0;2.0;3.0\n", StandardCharsets.UTF_8);
        
        double[][] data = CsvParser.parse(file);
        assertEquals(1, data.length);
        assertArrayEquals(new double[]{1.0, 2.0, 3.0}, data[0], EPS);
    }
    
    @Test
    void encodesSortedOneHotColumn() {
        double[][] data = {
                {10.0, 20.0},
                {11.0, 10.0},
                {12.0, 20.0}
        };
        
        CsvParser.OneHotResult res = CsvParser.toOneHot(data, 1);
        assertArrayEquals(new double[]{10.0, 20.0}, res.classLabels(), EPS);
        assertArrayEquals(new double[]{10.0, 0.0, 1.0}, res.data()[0], EPS);
        assertArrayEquals(new double[]{11.0, 1.0, 0.0}, res.data()[1], EPS);
    }
    
    @Test
    void rejectsNonFiniteValues(@TempDir Path tempDir) throws IOException {
        Path file = tempDir.resolve("bad.csv");
        Files.writeString(file, "x,y\n1.0,NaN\n", StandardCharsets.UTF_8);
        
        assertThrows(IllegalArgumentException.class, () -> CsvParser.parse(file));
    }
}
