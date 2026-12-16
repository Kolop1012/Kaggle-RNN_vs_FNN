package NeuralNetwork.model;

import java.util.Random;


public class Layer {
    
    private final Neuron[] neurons;
    private double[][] weights;
    private double[] lastInputs;
    private double[] lastRawInputs;
    private double[][] previousUpdates;
    

    public Layer(int inputNodes, ActivationFunction activationEnum) {
        neurons = new Neuron[inputNodes];
        for (int i = 0; i < inputNodes; i++) {
            neurons[i] = new Neuron(activationEnum);
        }
        this.weights = null;
    }
    
    public Layer(int currentNeurons, int previousNeurons, ActivationFunction activationEnum) {
        this(currentNeurons, previousNeurons, activationEnum, new Random());
    }
    
    Layer(int currentNeurons, int previousNeurons, ActivationFunction activationEnum, Random random) {
        neurons = new Neuron[currentNeurons];
        for (int i = 0; i < currentNeurons; i++) {
            neurons[i] = new Neuron(activationEnum);
        }
        
        // Spalte für den Bias (previousNeurons + 1)
        this.weights = new double[currentNeurons][previousNeurons + 1];
        this.previousUpdates = new double[currentNeurons][previousNeurons + 1];
        initWeights(random, previousNeurons);
    }
    
    Layer(Layer shared) {
        neurons = new Neuron[shared.neurons.length];
        for (int i = 0; i < neurons.length; i++) {
            neurons[i] = new Neuron(shared.neurons[i].getActivationFunction());
        }
        this.weights = shared.weights;
        this.previousUpdates = shared.previousUpdates;
    }
    
   
    private void initWeights(Random random, int previousNeurons) {
        double limit = Math.sqrt(6.0 / (previousNeurons + neurons.length));
        for (int i = 0; i < weights.length; i++) {
            for (int j = 0; j < previousNeurons; j++) {
                weights[i][j] = (random.nextDouble() * 2.0 - 1.0) * limit;
            }
        }
    }
    

    public void forward(Layer previousLayer) {
        if (weights == null)
            return; // Input-Schicht hat keine Vorgänger-Gewichte
        
        double[] prevValues = previousLayer.getValues();
        if (prevValues.length != inputCount()) {
            throw new IllegalArgumentException("Die Vorgängerschicht passt nicht zur Gewichtsmatrix.");
        }
        this.lastInputs = prevValues;
        this.lastRawInputs = new double[neurons.length];
        
        for (int i = 0; i < neurons.length; i++) {
            double sum = 0;
            
            // Summiere (Wert des vorherigen Neurons * Gewicht)
            for (int j = 0; j < prevValues.length; j++) {
                sum += prevValues[j] * weights[i][j];
            }
            // Bias aufaddieren (letztes Element in der Gewichtszeile)
            sum += weights[i][prevValues.length];
            
            lastRawInputs[i] = sum;
            // Wende die Aktivierungsfunktion im Neuron an
            neurons[i].activate(sum);
        }
    }
    
    private int inputCount() {
        return weights[0].length - 1;
    }
    
    public void setValuesFrom(int offset, double[] values) {
        if (offset < 0 || values == null || offset + values.length > neurons.length) {
            throw new IllegalArgumentException("Invalid slice bounds");
        }
        for (int i = 0; i < values.length; i++) {
            neurons[offset + i].setValue(values[i]);
        }
    }
    
    public double[] getValues() {
        double[] values = new double[neurons.length];
        for (int i = 0; i < neurons.length; i++) {
            values[i] = neurons[i].getValue();
        }
        return values;
    }
    
    public void copyValuesTo(int offset, double[] target) {
        if (offset < 0 || target == null || offset + neurons.length > target.length) {
            throw new IllegalArgumentException("Invalid target slice bounds");
        }
        for (int i = 0; i < neurons.length; i++) {
            target[offset + i] = neurons[i].getValue();
        }
    }
    
    public Neuron[] getNeurons() {
        return neurons;
    }
    public double[][] getWeights() {
        return weights;
    }
    

    double[] calculateDeltas(double[] nextLayerDeltas, double[][] nextLayerWeights, double[] targets) {
        int currentSize = neurons.length;
        double[] currentDeltas = new double[currentSize];
        
        // 1. Deltas für diese Schicht berechnen
        if (targets != null) {
            // Fall A: Ausgabeschicht (Output Layer)
            for (int i = 0; i < currentSize; i++) {
                double output = neurons[i].getValue();
                double derivative = neurons[i].getActivationFunction()
                                              .applyDerivative(lastRawInputs[i]);
                // Folie 10: Delta = f'(net) * (Zielwert - Ausgabe).
                currentDeltas[i] = (targets[i] - output) * derivative;
            }
        } else {
            // Fall B: Versteckte Schicht (Hidden Layer) - Fehler von rechts aufteilen
            for (int j = 0; j < currentSize; j++) {
                double sumError = 0;
                for (int k = 0; k < nextLayerWeights.length; k++) {
                    // Multiplikation mit transponierten Gewichten der rechten Schicht
                    sumError += nextLayerDeltas[k] * nextLayerWeights[k][j];
                }
                double derivative = neurons[j].getActivationFunction()
                                              .applyDerivative(lastRawInputs[j]);
                currentDeltas[j] = sumError * derivative;
            }
        }
        
        return currentDeltas;
    }
    
    void updateWeights(double[] deltas, double learningRate, double momentum) {
        int prevSize = lastInputs.length;
        for (int i = 0; i < neurons.length; i++) {
            for (int j = 0; j <= prevSize; j++) {
                double input = j == prevSize ? 1.0 : lastInputs[j];
                double update = momentum * previousUpdates[i][j] + learningRate * deltas[i] * input;
                weights[i][j] += update;
                previousUpdates[i][j] = update;
            }
        }
    }
    
  
    void addGradients(double[] deltas, double[][] sums) {
        int prevSize = lastInputs.length;
        for (int i = 0; i < neurons.length; i++) {
            for (int j = 0; j < prevSize; j++) {
                sums[i][j] += deltas[i] * lastInputs[j];
            }
            sums[i][prevSize] += deltas[i];
        }
    }
    
  
    void applyGradients(double[][] sums, double learningRate, double momentum) {
        for (int i = 0; i < weights.length; i++) {
            for (int j = 0; j < weights[i].length; j++) {
                double update = momentum * previousUpdates[i][j] + learningRate * sums[i][j];
                weights[i][j] += update;
                previousUpdates[i][j] = update;
            }
        }
    }
}
