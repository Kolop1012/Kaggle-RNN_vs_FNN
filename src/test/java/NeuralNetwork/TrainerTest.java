package NeuralNetwork;

import NeuralNetwork.config.TrainMode;
import NeuralNetwork.data.Samples;
import NeuralNetwork.model.ActivationFunction;
import NeuralNetwork.model.FFNeuralNetwork;
import NeuralNetwork.train.Trainer;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class TrainerTest {
    
    @Test
    void recordsLossAndValidationHistories() {
        FFNeuralNetwork net = new FFNeuralNetwork(new int[]{1, 2, 1}, ActivationFunction.SIGMOID, 123L);
        Samples train = Samples.of(new double[][]{{0.0}, {1.0}}, new double[][]{{0.0}, {1.0}});
        Samples val = Samples.of(new double[][]{{0.5}}, new double[][]{{0.5}});
        
        Trainer.TrainResult res = new Trainer(net, TrainMode.MOMENTUM, 0.5)
                .validateOn(val)
                .shuffle(123L)
                .quiet()
                .train(train, 4);
        
        assertEquals(4, res.lossHistory().size());
        assertEquals(4, res.validationHistory().size());
        assertEquals(4, res.epochSeconds().size());
        assertTrue(res.finalLoss() < res.lossHistory().getFirst());
    }
}
