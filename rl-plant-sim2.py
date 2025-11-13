import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, GRU, Bidirectional
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

class CannabisGrowthSimulator:
    def __init__(self):
        # Initial parameters
        self.days = 0
        self.stage = 'vegetative'
        self.plant_height = 0.1  # meters
        self.biomass = 0.01  # kg
        self.cannabinoid_content = 0.0  # percentage
        
        # Soil parameters
        self.soil = {
            'texture': (30, 30, 40),  # (peat%, coco_coir%, perlite%)
            'pH': 6.5,
            'npk': (3, 1, 2),  # (N, P, K ratio)
            'organic_matter': 5.0,  # percentage
            'microbial_activity': 0.8  # 0-1 scale
        }
        
        # Environmental parameters
        self.light = {
            'spectrum': 'full',  # full/blue/red/green
            'intensity': 8.0,    # 0-10 scale
            'photoperiod': 18    # hours/day
        }
        
        self.co2 = 9.0  # concentration level
        self.temperature = 25.0  # Celsius
        
        # Growth modifiers
        self._setup_growth_factors()

    # ... [Keep all other methods from CannabisGrowthSimulator] ...

class CannabisGrowthOptimizer:
    def __init__(self, simulation):
        self.sim = simulation
        self.scaler = MinMaxScaler()
        self.model = self._build_hybrid_model()
        self.parameter_space = {
            'pH': (5.5, 7.0),
            'npk_N': (1, 4),
            'npk_P': (1, 4), 
            'npk_K': (1, 4),
            'light_intensity': (6, 10),
            'co2': (6, 12)
        }

    # ... [Keep all methods from CannabisGrowthOptimizer] ...

# Main execution
if __name__ == "__main__":
    sim = CannabisGrowthSimulator()
    optimizer = CannabisGrowthOptimizer(sim)
    
    # Generate and train on simulated data
    X, y = optimizer.generate_training_data(num_samples=5000)
    optimizer.train_predictive_model(X, y)
    
    # Find optimal parameters
    best_params, best_yield = optimizer.optimize_parameters(num_iterations=1000)
    print(f"Optimal parameters: {best_params}")
    print(f"Predicted yield: {best_yield:.2f}")
    
    # Validate with actual simulation
    sim.__init__()
    sim.adjust_parameter('soil', 'pH', best_params['pH'])
    sim.adjust_parameter('soil', 'npk', best_params['npk'])
    sim.adjust_parameter('light', 'intensity', best_params['light_intensity'])
    sim.adjust_parameter('environment', 'co2', best_params['co2'])

    for _ in range(30):
        sim.simulate_day()

    print("\nValidation results:")
    print(sim.get_status())

