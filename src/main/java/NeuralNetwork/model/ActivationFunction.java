package NeuralNetwork.model;

import java.util.function.DoubleUnaryOperator;

/**
 * Aktivierungsfunktionen mit zugehöriger Ableitung.
 * Nutzt {@link DoubleUnaryOperator}, um Boxing zu vermeiden.
 */
public enum ActivationFunction {
    
    LINEAR(x -> x, x -> 1.0),
    
    SIGMOID(x -> 1.0 / (1.0 + Math.exp(-x)), x -> {
        double s = 1.0 / (1.0 + Math.exp(-x));
        return s * (1.0 - s);
    }),
    
    RELU(x -> Math.max(0.0, x), x -> x > 0.0 ? 1.0 : 0.0),
    
    TANH(Math::tanh, x -> {
        double t = Math.tanh(x);
        return 1.0 - t * t;
    });
    
    private final DoubleUnaryOperator function;
    private final DoubleUnaryOperator derivative;
    
    ActivationFunction(DoubleUnaryOperator function, DoubleUnaryOperator derivative) {
        this.function = function;
        this.derivative = derivative;
    }
    
    public double apply(double x) { return function.applyAsDouble(x); }
    public double applyDerivative(double x) { return derivative.applyAsDouble(x); }
}
