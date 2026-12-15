package NeuralNetwork;

import NeuralNetwork.train.LearningRateScheduler;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class LearningRateShedulerTest {
    
    private static final double EPS = 1e-9;
    
    @Test
    void reducesRateAfterPatienceAndRespectsMinimum() {
        LearningRateScheduler scheduler = new LearningRateScheduler(2, 0.5, 0.1, 1e-3);
        
        assertEquals(0.4, scheduler.nextRate(0.4, 1.0), EPS);
        assertEquals(0.4, scheduler.nextRate(0.4, 1.0), EPS); // Plateau 1
        assertEquals(0.2, scheduler.nextRate(0.4, 1.0), EPS); // Plateau 2 -> 0.2
        assertEquals(0.2, scheduler.nextRate(0.2, 1.0), EPS); // Plateau 1
        assertEquals(0.1, scheduler.nextRate(0.2, 1.0), EPS); // Plateau 2 -> min 0.1
    }
    
    @Test
    void rejectsInvalidConstructorArgs() {
        assertThrows(IllegalArgumentException.class,
                () -> new LearningRateScheduler(0, 0.5, 0.01, 1e-4));
        assertThrows(IllegalArgumentException.class,
                () -> new LearningRateScheduler(1, 1.0, 0.01, 1e-4));
    }
}
