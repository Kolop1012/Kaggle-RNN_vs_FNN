package NeuralNetwork;

import NeuralNetwork.data.CsvParser;
import NeuralNetwork.data.Dataset;
import NeuralNetwork.data.SalesSeries;
import NeuralNetwork.data.SalesWindows;
import NeuralNetwork.data.Scaler;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDate;

import static org.junit.jupiter.api.Assertions.*;

class DataTest {
    
    private static final double EPS = 1e-9;
    
    @Test
    void csvParserHandlesBomCommentsSemicolonAndOneHot(@TempDir Path tempDir) throws IOException {
        Path file = tempDir.resolve("data.csv");
        Files.writeString(file, "\uFEFF# Kommentar\nx1;x2;y\n\n0.0;1.0;2.0\n1.0;0.0;1.0\n",
                StandardCharsets.UTF_8);
        
        double[][] rows = CsvParser.parse(file);
        assertEquals(2, rows.length);
        assertArrayEquals(new double[]{0.0, 1.0, 2.0}, rows[0], EPS);
        
        CsvParser.OneHotResult oh = CsvParser.toOneHot(rows, 2);
        assertArrayEquals(new double[]{1.0, 2.0}, oh.classLabels(), EPS);
        assertArrayEquals(new double[]{0.0, 1.0, 0.0, 1.0}, oh.data()[0], EPS);
    }
    
    @Test
    void datasetAndScalerWorkAsExpected() {
        double[][] raw = {{10.0, 5.0, 2.0}, {20.0, 5.0, 4.0}};
        Dataset ds = new Dataset(raw, new int[]{2, 2});
        assertEquals(2, ds.inputCount());
        assertEquals(1, ds.outputCount());
        assertArrayEquals(new double[]{10.0, 5.0}, ds.extractInput(0), EPS);
        
        Scaler scaler = Scaler.fit(new double[][]{{10.0, 5.0}, {30.0, 5.0}});
        double[][] scaled = scaler.apply(new double[][]{{20.0, 5.0}});
        assertEquals(0.5, scaled[0][0], EPS);
        assertEquals(0.0, scaled[0][1], EPS);
        assertEquals(30.0, scaler.unscale(0, 1.0), EPS);
    }
    
    @Test
    void salesSeriesAndWindowsDetectGapsAndDuplicates(@TempDir Path tempDir) throws IOException {
        Path csv = tempDir.resolve("train.csv");
        Files.writeString(csv, """
                id,date,store_nbr,family,sales,onpromotion
                1,2020-01-01,1,CLEANING,10.0,0
                2,2020-01-02,1,CLEANING,20.0,0
                3,2020-01-03,1,CLEANING,30.0,0
                4,2020-01-03,1,CLEANING,99.0,0
                """);
        
        SalesSeries series = SalesSeries.load(csv);
        assertEquals(LocalDate.of(2020, 1, 1), series.start());
        assertEquals(1, series.duplicates());
        assertTrue(Double.isNaN(series.sales(0)[2]));
        
        int[] cases = series.windows(1, 1, 2); // d=1 nutzt Tag 0 (10.0) als Fenster und Tag 1 (20.0) als Ziel
        SalesWindows sw = new SalesWindows(series, new double[][]{series.sales(0)}, 1, cases);
        assertEquals(1, cases.length);
        assertEquals(10.0, sw.input(0)[0], EPS);
    }
}
