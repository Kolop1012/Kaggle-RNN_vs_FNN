package NeuralNetwork;

import NeuralNetwork.model.ActivationFunction;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import static org.junit.jupiter.api.Assertions.assertEquals;

public class ActivationFunctionTest {
    private static final double EPS = 1e-6;
    
    @ParameterizedTest
    @CsvSource({
            "LINEAR, -2.0, -2.0, 1.0",
            "RELU, -1.5, 0.0, 0.0",
            "RELU, 3.0, 3.0, 1.0",
            "SIGMOID, 0.0, 0.5, 0.25",
            "TANH, 0.0, 0.0, 1.0"
    })
    void appliesFunctionAndDerivative(ActivationFunction fn, double x, double expectedValue, double expectedDeriv) {
        assertEquals(expectedValue, fn.apply(x), EPS);
        assertEquals(expectedDeriv, fn.applyDerivative(x), EPS);
    }
}
