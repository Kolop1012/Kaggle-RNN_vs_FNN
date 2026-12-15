package NeuralNetwork;

import NeuralNetwork.model.ActivationFunction;
import NeuralNetwork.model.Layer;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class LayerTest {
    
    private static final double EPS = 1e-6;
    
    @Test
    void forwardComputesWeightedSumPlusBias() {
        Layer prev = new Layer(2, ActivationFunction.LINEAR);
        prev.getNeurons()[0].setValue(1.5);
        prev.getNeurons()[1].setValue(-2.0);
        
        Layer layer = new Layer(1, 2, ActivationFunction.LINEAR);
        layer.getWeights()[0][0] = 2.0;
        layer.getWeights()[0][1] = 0.5;
        layer.getWeights()[0][2] = 1.0; // Bias: 1.5*2.0 + (-2.0)*0.5 + 1.0 = 3.0
        
        layer.forward(prev);
        assertEquals(3.0, layer.getValues()[0], EPS);
        assertThrows(IllegalArgumentException.class,
                () -> layer.forward(new Layer(1, ActivationFunction.LINEAR)));
    }
}
