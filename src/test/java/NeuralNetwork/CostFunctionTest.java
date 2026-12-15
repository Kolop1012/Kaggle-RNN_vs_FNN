package NeuralNetwork;

import NeuralNetwork.model.LossFunction;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class CostFunctionTest {
    
    private static final double EPS = 1e-9;
    
    @Test
    void computesHalfAndMeanSquaredError() {
        double[] out = {1.0, 3.0};
        double[] target = {2.0, 1.0};
        
        assertEquals(2.5, LossFunction.HALF_SQUARED_ERROR.calculate(out, target), EPS);
        assertEquals(2.5, LossFunction.MEAN_SQUARED_ERROR.calculate(out, target), EPS);
    }
    
    @Test
    void rejectsMismatchedOrEmptyArrays() {
        assertThrows(IllegalArgumentException.class,
                () -> LossFunction.HALF_SQUARED_ERROR.calculate(new double[]{1.0}, new double[]{1.0, 2.0}));
        assertThrows(IllegalArgumentException.class,
                () -> LossFunction.MEAN_SQUARED_ERROR.calculate(new double[0], new double[0]));
    }
}
