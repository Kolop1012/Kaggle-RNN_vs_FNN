package NeuralNetwork;

import NeuralNetwork.config.TrainMode;
import NeuralNetwork.data.Samples;
import NeuralNetwork.data.Scaler;
import NeuralNetwork.data.ShopData;
import NeuralNetwork.eval.Evaluator;
import NeuralNetwork.model.ActivationFunction;
import NeuralNetwork.model.FFNeuralNetwork;
import NeuralNetwork.model.TrainableNetwork;
import NeuralNetwork.train.LearningRateScheduler;
import NeuralNetwork.train.Trainer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

class ShopEvalAndTrainTest {
    
    private static final double EPS = 1e-6;
    
    @Test
    void shopDataJoinsTablesAndIgnoresTransferredHolidays(@TempDir Path dir) throws IOException {
        Files.writeString(dir.resolve("stores.csv"),
                "store_nbr,city,state,type,cluster\n1,Quito,Pichincha,D,13\n");
        Files.writeString(dir.resolve("oil.csv"),
                "date,dcoilwtico\n2020-01-01,60.0\n2020-01-02,\n");
        Files.writeString(dir.resolve("holidays_events.csv"),
                "date,type,locale,locale_name,description,transferred\n2020-01-02,Holiday,National,Ecuador,Day,True\n");
        Files.writeString(dir.resolve("train.csv"),
                "id,date,store_nbr,family,sales,onpromotion\n1,2020-01-02,1,GROCERY I,4.0,0\n");
        
        double[][] rows = new ShopData(dir).rows("train.csv");
        assertEquals(1, rows.length);
        assertEquals(60.0, rows[0][11], EPS);
        assertEquals(0.0, rows[0][12], EPS);
        assertEquals(Math.log1p(4.0), rows[0][13], EPS);
    }
    
    @Test
    void evaluatorAndTrainerWorkEndToEnd() {
        TrainableNetwork stub = new TrainableNetwork() {
            @Override public double[] feedForward(double[] inputValues) { return new double[]{0.2, 0.8}; }
            @Override public void train(double learningRate, double[] targets, double momentum) {}
            @Override public int parameterCount() { return 4; }
        };
        Scaler scaler = Scaler.fit(new double[][]{{0.0,1.0}, {1.0,0.0}});
        Evaluator eval = new Evaluator(stub, scaler, true);
        assertEquals(100.0, eval.evaluate(new double[][]{{0.0}}, new double[][]{{0.0, 1.0}}).accuracy(), EPS);
        
        LearningRateScheduler sched = new LearningRateScheduler(1, 0.5, 0.1, 1e-3);
        sched.nextRate(0.5, 1.0);
        assertEquals(0.25, sched.nextRate(0.5, 1.0), EPS);
        
        FFNeuralNetwork net = new FFNeuralNetwork(new int[]{1, 2, 1}, ActivationFunction.SIGMOID, 99L);
        Samples samples = Samples.of(new double[][]{{0.0}, {1.0}}, new double[][]{{0.0}, {1.0}});
        Trainer.TrainResult res = new Trainer(net, TrainMode.SGD, 0.5).quiet().train(samples, 3);
        assertEquals(3, res.lossHistory().size());
        assertTrue(res.finalLoss() < res.lossHistory().getFirst());
    }
}
