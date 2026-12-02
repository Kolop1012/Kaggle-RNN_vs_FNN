package NeuralNetwork;

import NeuralNetwork.model.ActivationFunction;
import NeuralNetwork.model.RecurrentNeuralNetwork;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class RecurrentNeuralNetworkTest {
    
    private static final double[][] SEQUENCE = { { 0.2, -0.4 }, { 0.9, 0.1 }, { -0.7, 0.5 }, { 0.3, 0.8 } };
    private static final double[] EXTRA = { 0.6 };
    
    @Test
    void bpttGradientsMatchFiniteDifferences() {
        RecurrentNeuralNetwork net = new RecurrentNeuralNetwork(2, 3, 1, ActivationFunction.TANH,
                ActivationFunction.SIGMOID, 123L);
        
        double error = net.gradientCheck(SEQUENCE, EXTRA, 0.9, 1e-5);
        
        assertTrue(error < 1e-6, "Größte relative Abweichung der BPTT-Gradienten: " + error);
    }
    
    @Test
    void stateIsResetForEverySequence() {
        RecurrentNeuralNetwork net = new RecurrentNeuralNetwork(2, 3, 1, ActivationFunction.TANH,
                ActivationFunction.SIGMOID, 42L);
        
        double first = net.feedForward(SEQUENCE, EXTRA);
        net.feedForward(new double[][]{ { 1.0, 1.0 }, { -1.0, -1.0 } }, EXTRA);
        
        assertEquals(first, net.feedForward(SEQUENCE, EXTRA));
    }
    
    @Test
    void outputDependsOnOrderOfSequence() {
        RecurrentNeuralNetwork net = new RecurrentNeuralNetwork(2, 3, 1, ActivationFunction.TANH,
                ActivationFunction.SIGMOID, 42L);
        double[][] reversed = { SEQUENCE[3], SEQUENCE[2], SEQUENCE[1], SEQUENCE[0] };
        
        assertNotEquals(net.feedForward(SEQUENCE, EXTRA), net.feedForward(reversed, EXTRA));
    }
    
    @Test
    void trainingReducesLoss() {
        RecurrentNeuralNetwork net = new RecurrentNeuralNetwork(2, 3, 1, ActivationFunction.TANH,
                ActivationFunction.SIGMOID, 42L);
        double before = Math.abs(0.9 - net.feedForward(SEQUENCE, EXTRA));
        
        net.train(0.5, new double[]{ 0.9 });
        
        assertTrue(Math.abs(0.9 - net.feedForward(SEQUENCE, EXTRA)) < before);
    }
    
    @Test
    void trainThrowsWithoutPriorFeedForward() {
        RecurrentNeuralNetwork net = new RecurrentNeuralNetwork(2, 3, 1, ActivationFunction.TANH,
                ActivationFunction.SIGMOID, 42L);
        
        assertThrows(IllegalStateException.class, () -> net.train(0.1, new double[]{ 1.0 }));
    }
}
