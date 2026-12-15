package NeuralNetwork;

import NeuralNetwork.model.ActivationFunction;
import NeuralNetwork.model.FFNeuralNetwork;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class FFNeuralNetworkTest {
    
    @Test
    void validatesTopologyAndRequiresForwardBeforeTrain() {
        assertThrows(IllegalArgumentException.class,
                () -> new FFNeuralNetwork(new int[]{2}, ActivationFunction.SIGMOID));
        
        FFNeuralNetwork net = new FFNeuralNetwork(new int[]{2, 3, 1}, ActivationFunction.LINEAR, 7L);
        assertEquals(2 * 3 + 3 + 3 * 1 + 1, net.parameterCount());
        assertThrows(IllegalStateException.class, () -> net.train(0.1, new double[]{0.0}));
    }
    
    @Test
    void forwardAndTrainUpdateOutput() {
        FFNeuralNetwork net = new FFNeuralNetwork(new int[]{1, 2, 1}, ActivationFunction.LINEAR, 42L);
        double before = net.feedForward(new double[]{1.0})[0];
        double desired = before + 2.0;
        
        net.train(0.1, new double[]{desired}, 0.0);
        double after = net.feedForward(new double[]{1.0})[0];
        
        assertTrue(after > before);
        assertTrue(Math.abs(desired - after) < Math.abs(desired - before));
    }
}
