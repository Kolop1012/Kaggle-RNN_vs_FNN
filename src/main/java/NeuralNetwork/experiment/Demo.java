package NeuralNetwork.experiment;

import NeuralNetwork.config.DemoConfig;
import NeuralNetwork.data.Dataset;
import NeuralNetwork.data.Scaler;
import NeuralNetwork.data.ShopData;
import NeuralNetwork.eval.Evaluator;
import NeuralNetwork.model.ActivationFunction;
import NeuralNetwork.model.FFNeuralNetwork;
import NeuralNetwork.train.Trainer;
import NeuralNetwork.viz.NetworkVisualizer;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * Demo-Einstieg: XOR oder ShopData. Delegiert Parsing an {@link DemoConfig},
 * Training an {@link Trainer}, Auswertung an {@link Evaluator}.
 */
public class Demo {
    
    public static void run(DemoConfig cfg) throws IOException {
        Dataset ds = cfg.dataset();
        
        double[][] rawInputs = ds.extractAllInputs();
        double[][] rawTargets = ds.extractAllTargets();
        Scaler inputScaler = Scaler.fit(rawInputs);
        Scaler targetScaler = Scaler.fit(rawTargets);
        double[][] inputs = inputScaler.apply(rawInputs);
        double[][] targets = targetScaler.apply(rawTargets);
        
        FFNeuralNetwork net = new FFNeuralNetwork(
                new int[]{ ds.inputCount(), cfg.hiddenNeurons(), ds.outputCount() },
                ActivationFunction.SIGMOID, 42L);
        
        System.out.printf("Muster: %d | Netz: %d-%d-%d | Modus: %s | Epochen: %d | One-Hot: %s%n",
                ds.size(), ds.inputCount(), cfg.hiddenNeurons(), ds.outputCount(),
                cfg.mode(), cfg.epochs(), cfg.oneHot());
        
        Trainer.TrainResult trainResult =
                new Trainer(net, cfg.mode(), cfg.shop() == null ? 1.0 : 0.01)
                        .train(inputs, targets, cfg.epochs());
        
        Evaluator evaluator = new Evaluator(net, targetScaler, cfg.oneHot());
        Evaluator.EvalResult evalResult = cfg.shop() == null
                ? evaluator.evaluate(inputs, rawTargets)
                : evaluator.evaluateLog(inputs, rawTargets);
        
        if (cfg.shop() != null)
            writeSubmission(cfg, net, inputScaler, targetScaler);
        
        try {
            NetworkVisualizer.saveVisualization(Outputs.file("grafik_auswertung.png"), trainResult.lossHistory(),
                    new int[]{ ds.inputCount(), cfg.hiddenNeurons(), ds.outputCount() },
                    net.getWeights(), net.getBiases(), cfg.mode(),
                    trainResult.finalLearningRate(), cfg.epochs(),
                    evalResult.correct(), evalResult.total());
        } catch (Throwable t) {
            System.err.println("Warnung: Visualisierung fehlgeschlagen (" +
                    t.getClass().getSimpleName() + ") – Training war erfolgreich.");
        }
    }
    
    private static void writeSubmission(DemoConfig cfg, FFNeuralNetwork net,
                                        Scaler inputScaler, Scaler targetScaler) throws IOException {
        Dataset test = new Dataset(cfg.shop().rows("test.csv"),
                new int[]{ ShopData.FEATURES, ShopData.FEATURES });
        double[][] inputs = inputScaler.apply(test.extractAllInputs());
        StringBuilder csv = new StringBuilder("id,sales\n");
        for (int i = 0; i < inputs.length; i++) {
            double sales = Math.max(0.0,
                    Math.expm1(targetScaler.unscale(0, net.feedForward(inputs[i])[0])));
            csv.append((long) test.extractTarget(i)[0]).append(',').append(sales).append('\n');
        }
        Files.writeString(Outputs.file("submission.csv"), csv);
        System.out.println("submission.csv geschrieben (" + inputs.length + " Vorhersagen).");
    }
}
