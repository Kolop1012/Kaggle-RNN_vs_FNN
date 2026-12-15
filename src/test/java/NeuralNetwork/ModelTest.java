package NeuralNetwork;

import NeuralNetwork.model.ActivationFunction;
import NeuralNetwork.model.FFNeuralNetwork;
import NeuralNetwork.model.LossFunction;
import NeuralNetwork.model.RecurrentNeuralNetwork;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import static org.junit.jupiter.api.Assertions.*;

class ModelTest {
    
    private static final double EPS = 1e-6;
    
    @ParameterizedTest
    @CsvSource({
            "LINEAR, 2.5, 2.5, 1.0",
            "RELU, -3.0, 0.0, 0.0",
            "SIGMOID, 0.0, 0.5, 0.25",
            "TANH, 0.0, 0.0, 1.0"
    })
    void activationFunctionComputesValueAndDerivative(ActivationFunction fn, double x,
                                                      double val, double deriv) {
        assertEquals(val, fn.apply(x), EPS);
        assertEquals(deriv, fn.applyDerivative(x), EPS);
    }
    
    @Test
    void lossFunctionsComputeAndValidate() {
        double hse = LossFunction.HALF_SQUARED_ERROR.calculate(new double[]{1.0, 3.0}, new double[]{2.0, 1.0});
        double mse = LossFunction.MEAN_SQUARED_ERROR.calculate(new double[]{1.0, 3.0}, new double[]{2.0, 1.0});
        assertEquals(2.5, hse, EPS);
        assertEquals(2.5, mse, EPS);
        assertThrows(IllegalArgumentException.class,
                () -> LossFunction.HALF_SQUARED_ERROR.calculate(new double[]{1.0}, new double[]{1.0, 2.0}));
    }
    
    @Test
    void ffnRequiresFeedForwardBeforeTrainAndLearnsXor() {
        FFNeuralNetwork net = new FFNeuralNetwork(new int[]{2, 4, 1}, ActivationFunction.SIGMOID, 42L);
        assertEquals(17, net.parameterCount());
        assertThrows(IllegalStateException.class, () -> net.train(0.5, new double[]{0.0}));
        
        double[][] x = {{0.0, 0.0}, {0.0, 1.0}, {1.0, 0.0}, {1.0, 1.0}};
        double[][] y = {{0.0}, {1.0}, {1.0}, {0.0}};
        for (int e = 0; e < 5000; e++) {
            for (int i = 0; i < x.length; i++) {
                net.feedForward(x[i]);
                net.train(1.0, y[i], 0.5);
            }
        }
        assertEquals(0.0, net.feedForward(x[0])[0], 0.15);
        assertEquals(1.0, net.feedForward(x[1])[0], 0.15);
    }
    
    @Test
    void rnnGradientCheckPasses() {
        RecurrentNeuralNetwork rnn = new RecurrentNeuralNetwork(
                3, 4, 2, ActivationFunction.TANH, ActivationFunction.SIGMOID, 7L);
        double[][] seq = {{0.2, -0.4, 0.5}, {-0.1, 0.7, -0.3}};
        assertTrue(rnn.gradientCheck(seq, new double[]{0.4, -0.5}, 0.75, 1e-5) < 1e-6);
    }
}
