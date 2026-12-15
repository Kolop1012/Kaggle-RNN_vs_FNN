package NeuralNetwork;

import NeuralNetwork.data.Scaler;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class ScalerTest {
    
    private static final double EPS = 1e-9;
    
    @Test
    void scalesUnscalesAndHandlesConstantColumn() {
        Scaler scaler = Scaler.fit(new double[][]{
                {0.0, 42.0},
                {10.0, 42.0}
        });
        
        assertEquals(0.5, scaler.scale(0, 5.0), EPS);
        assertEquals(0.0, scaler.scale(1, 42.0), EPS);
        assertEquals(10.0, scaler.unscale(0, 1.0), EPS);
        assertEquals(42.0, scaler.unscale(1, 0.0), EPS);
        assertEquals(10.0, scaler.rmsleFromLoss(0.5), EPS);
    }
}
