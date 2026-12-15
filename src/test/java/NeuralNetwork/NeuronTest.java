package NeuralNetwork;

import NeuralNetwork.model.ActivationFunction;
import NeuralNetwork.model.Neuron;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class NeuronTest {
    
    private static final double EPS = 1e-9;
    
    @Test
    void setsRawValueAndAppliesActivation() {
        Neuron neuron = new Neuron(ActivationFunction.SIGMOID);
        assertEquals(0.0, neuron.getValue(), EPS);
        
        neuron.setValue(3.0);
        assertEquals(3.0, neuron.getValue(), EPS);
        
        neuron.activate(0.0);
        assertEquals(0.5, neuron.getValue(), EPS);
    }
}
