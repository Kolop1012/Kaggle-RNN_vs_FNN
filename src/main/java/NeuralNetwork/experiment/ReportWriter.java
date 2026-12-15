package NeuralNetwork.experiment;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;

final class ReportWriter {
    
    static void writeTuning(Path file, List<Run> runs) throws IOException {
        StringBuilder csv = new StringBuilder("model,window,learning_rate,val_loss,val_rmsle\n");
        for (Run r : runs)
            csv.append(String.format(Locale.ROOT, "%s,%d,%s,%.6f,%.6f%n",
                    r.name(), r.window(), r.learningRate(),
                    r.result() == null ? Double.NaN : r.result().validationHistory().getLast(),
                    r.valRmsle()));
        Files.writeString(file, csv);
    }
    
    static void writeHistory(Path file, Run ffn, Run rnn, int epochs) throws IOException {
        StringBuilder csv = new StringBuilder(
                "epoch,ffn_train_loss,ffn_train_rmsle,ffn_val_loss,ffn_val_rmsle," +
                        "rnn_train_loss,rnn_train_rmsle,rnn_val_loss,rnn_val_rmsle," +
                        "ffn_train_seconds,rnn_train_seconds\n");
        double[][] fh = ffn.history(), rh = rnn.history();
        double[] fs = ffn.epochSeconds(), rs = rnn.epochSeconds();
        for (int e = 0; e < epochs; e++) {
            double[] f = fh[e], r = rh[e];
            csv.append(String.format(Locale.ROOT,
                    "%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.3f,%.3f%n",
                    e + 1, f[0], f[1], f[2], f[3], r[0], r[1], r[2], r[3], fs[e], rs[e]));
        }
        Files.writeString(file, csv);
    }
    
    static void writePerformance(Path file, List<Run> finals, double[] micros, double[] testRmsle)
            throws IOException {
        StringBuilder csv = new StringBuilder(
                "model,parameters,train_seconds_per_epoch,train_cases_per_second," +
                        "prediction_microseconds,test_rmsle\n");
        for (int i = 0; i < 2; i++) {
            Run r = finals.get(i);
            double throughput = r.trainCases() / r.secondsPerEpoch();
            csv.append(String.format(Locale.ROOT, "%s,%d,%.3f,%.0f,%.3f,%.5f%n",
                    r.name(), r.net().parameterCount(), r.secondsPerEpoch(),
                    throughput, micros[i], testRmsle[i]));
        }
        Files.writeString(file, csv);
    }
}
