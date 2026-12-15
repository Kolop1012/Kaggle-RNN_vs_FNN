package NeuralNetwork.experiment;

import NeuralNetwork.eval.Evaluator;
import NeuralNetwork.model.TrainableNetwork;
import NeuralNetwork.train.Trainer;

import java.util.Arrays;

/**
 * Ein Trainingslauf eines Netzes mit Verlauf und Validierungs-RMSLE.
 */
record Run(String name, int window, double learningRate, TrainableNetwork net, Evaluator evaluator,
           Trainer.TrainResult result, double valRmsle, int trainCases) {
    
    /** Je Epoche {@code {Trainings-Loss, Trainings-RMSLE, Validierungs-Loss, Validierungs-RMSLE}}. */
    double[][] history() {
        double[][] history = new double[result.lossHistory().size()][];
        for (int e = 0; e < history.length; e++) {
            double train = result.lossHistory().get(e);
            double val = result.validationHistory().get(e);
            history[e] = new double[]{
                    train, evaluator.rmsleFromLoss(train),
                    val, evaluator.rmsleFromLoss(val)
            };
        }
        return history;
    }
    
    double[] epochSeconds() {
        return result.epochSeconds().stream().mapToDouble(Double::doubleValue).toArray();
    }
    
    double secondsPerEpoch() {
        return Arrays.stream(epochSeconds()).average().orElse(0.0);
    }
}
