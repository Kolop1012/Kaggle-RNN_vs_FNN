package NeuralNetwork;

import NeuralNetwork.config.ComparisonConfig;
import NeuralNetwork.config.DemoConfig;
import NeuralNetwork.config.TrainMode;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDate;

import static org.junit.jupiter.api.Assertions.*;

class ConfigTest {
    
    private static final double EPS = 1e-9;
    
    @ParameterizedTest
    @CsvSource({
            "sgd, SGD, 0.0, false",
            "MOMENTUM, MOMENTUM, 0.9, false",
            "Adaptive, ADAPTIVE, 0.9, true"
    })
    void trainModeParseSetsExpectedProperties(String raw, TrainMode expected,
                                              double momentum, boolean adaptive) {
        TrainMode mode = TrainMode.parse(raw);
        assertEquals(expected, mode);
        assertEquals(momentum, mode.momentum(), EPS);
        assertEquals(adaptive, mode.usesAdaptiveScheduler());
    }
    
    @Test
    void trainModeRejectsUnknownValue() {
        assertThrows(IllegalArgumentException.class, () -> TrainMode.parse("adam"));
    }
    
    @Test
    void comparisonConfigParsesArgsAndValidates(@TempDir Path tempDir) throws IOException {
        Path trainCsv = tempDir.resolve("train.csv");
        Files.writeString(trainCsv, "id,date,store_nbr,family,sales,onpromotion\n1,2016-08-15,1,GROCERY I,10.0,0\n");
        
        ComparisonConfig cfg = ComparisonConfig.parse(new String[]{
                "dir=" + tempDir, "mode=momentum", "windows=7,14", "lrs=0.5,0.1",
                "hidden=8", "epochs=5", "tuneEpochs=2", "sample=100",
                "valStart=2016-08-16", "testStart=2017-02-16", "seed=123"
        });
        
        assertEquals(trainCsv, cfg.trainCsv());
        assertArrayEquals(new int[]{7, 14}, cfg.windows());
        assertArrayEquals(new double[]{0.5, 0.1}, cfg.learningRates(), EPS);
        assertEquals(LocalDate.of(2016, 8, 16), cfg.valStart());
        assertThrows(IllegalArgumentException.class,
                () -> ComparisonConfig.parse(new String[]{"dir=" + tempDir, "epochs=0"}));
    }
    
    @Test
    void demoConfigParsesOneHotAndRange(@TempDir Path tempDir) throws IOException {
        Path csv = tempDir.resolve("cls.csv");
        Files.writeString(csv, "f1,f2,label\n1.0,2.0,10.0\n2.0,3.0,20.0\n3.0,4.0,10.0\n");
        
        DemoConfig cfg = DemoConfig.parse(new String[]{
                csv.toString(), "sgd", "50", "2-2", "6", "one-hot"
        });
        
        assertTrue(cfg.oneHot());
        assertArrayEquals(new double[]{10.0, 20.0}, cfg.classLabels(), EPS);
        assertEquals(2, cfg.dataset().inputCount());
        assertEquals(2, cfg.dataset().outputCount());
    }
}
