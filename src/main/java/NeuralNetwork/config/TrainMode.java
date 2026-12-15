package NeuralNetwork.config;

/**
 * Trainingsmodus mit zugehörigem Momentum und Scheduler-Flag.
 */
public enum TrainMode {
    SGD(0.0, false),
    MOMENTUM(0.9, false),
    ADAPTIVE(0.9, true);
    
    private final double momentum;
    private final boolean adaptiveScheduler;
    
    TrainMode(double momentum, boolean adaptiveScheduler) {
        this.momentum = momentum;
        this.adaptiveScheduler = adaptiveScheduler;
    }
    
    public double momentum() { return momentum; }
    public boolean usesAdaptiveScheduler() { return adaptiveScheduler; }
    
    public static TrainMode parse(String s) {
        return switch (s.toLowerCase()) {
            case "sgd" -> SGD;
            case "momentum" -> MOMENTUM;
            case "adaptive" -> ADAPTIVE;
            default -> throw new IllegalArgumentException("Unbekannter Modus: " + s);
        };
    }
    
    public static String choices() { return "sgd|momentum|adaptive"; }
}
