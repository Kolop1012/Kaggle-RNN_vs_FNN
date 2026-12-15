package NeuralNetwork;

import NeuralNetwork.data.Samples;
import NeuralNetwork.data.Scaler;
import NeuralNetwork.eval.Evaluator;
import NeuralNetwork.model.TrainableNetwork;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class EvaluatorTest {
    
    private static final double EPS = 1e-6;
    
    @Test
    void evaluatesClassificationAndRegressionMetrics() {
        TrainableNetwork net = new TrainableNetwork() {
            @Override public double[] feedForward(double[] inputValues) { return new double[]{0.1, 0.9}; }
            @Override public void train(double learningRate, double[] targets, double momentum) {}
            @Override public int parameterCount() { return 2; }
        };
        Scaler scaler = Scaler.fit(new double[][]{{0.0,1.0}, {1.0,0.0}});
        Evaluator eval = new Evaluator(net, scaler, true);
        
        Evaluator.EvalResult res = eval.evaluate(new double[][]{{0.0}}, new double[][]{{0.0, 1.0}});
        assertEquals(1, res.correct());
        assertEquals(100.0, res.accuracy(), EPS);
        
        Samples samples = Samples.of(new double[][]{{0.0}}, new double[][]{{0.1}});
        assertArrayEquals(new double[]{0.1}, eval.predict(samples), EPS);
        assertEquals(0.0, eval.rmsle(samples), EPS);
    }
}
