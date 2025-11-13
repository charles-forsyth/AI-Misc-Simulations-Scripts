import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, GRU, Bidirectional
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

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

    def _build_hybrid_model(self):
        model = Sequential([
            Bidirectional(LSTM(64, return_sequences=True), input_shape=(30, 6)),
            GRU(32),
            Dense(128, activation='relu'),
            Dense(64, activation='relu'),
            Dense(3)  # Predicts height, biomass, cannabinoids
        ])
        model.compile(optimizer='adam', loss='mse')
        return model

    def generate_training_data(self, num_samples=1000):
        X, y = [], []
        for _ in range(num_samples):
            params = {
                'pH': np.random.uniform(*self.parameter_space['pH']),
                'npk': (
                    np.random.randint(*self.parameter_space['npk_N']),
                    np.random.randint(*self.parameter_space['npk_P']),
                    np.random.randint(*self.parameter_space['npk_K'])
                ),
                'light_intensity': np.random.uniform(*self.parameter_space['light_intensity']),
                'co2': np.random.uniform(*self.parameter_space['co2'])
            }
            
            # Reset and run simulation with random parameters
            self.sim.__init__()
            self.sim.adjust_parameter('soil', 'pH', params['pH'])
            self.sim.adjust_parameter('soil', 'npk', params['npk'])
            self.sim.adjust_parameter('light', 'intensity', params['light_intensity'])
            self.sim.adjust_parameter('environment', 'co2', params['co2'])
            
            daily_params = []
            for _ in range(30):
                self.sim.simulate_day()
                daily_params.append([
                    self.sim.soil['pH'],
                    *self.sim.soil['npk'],
                    self.sim.light['intensity'],
                    self.sim.co2
                ])
            
            X.append(daily_params)
            y.append([
                self.sim.plant_height,
                self.sim.biomass,
                self.sim.cannabinoid_content
            ])
        
        return np.array(X), np.array(y)

    def train_predictive_model(self, X, y):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
        X_train = self.scaler.fit_transform(X_train.reshape(-1, 6)).reshape(-1, 30, 6)
        X_test = self.scaler.transform(X_test.reshape(-1, 6)).reshape(-1, 30, 6)
        
        self.model.fit(X_train, y_train, 
                      epochs=100, 
                      batch_size=32,
                      validation_data=(X_test, y_test))
        
    def optimize_parameters(self, num_iterations=100):
        best_params = None
        best_yield = 0
        
        for _ in range(num_iterations):
            # Generate candidate parameters
            candidate = {
                'pH': np.random.uniform(*self.parameter_space['pH']),
                'npk': (
                    np.random.randint(*self.parameter_space['npk_N']),
                    np.random.randint(*self.parameter_space['npk_P']),
                    np.random.randint(*self.parameter_space['npk_K'])
                ),
                'light_intensity': np.random.uniform(*self.parameter_space['light_intensity']),
                'co2': np.random.uniform(*self.parameter_space['co2'])
            }
            
            # Predict outcome
            simulated = np.array([[candidate['pH'], *candidate['npk'], 
                                 candidate['light_intensity'], candidate['co2']]]*30)
            simulated = self.scaler.transform(simulated).reshape(1, 30, 6)
            prediction = self.model.predict(simulated)[0]
            
            # Optimize for biomass and cannabinoids
            current_yield = prediction[1] * 0.7 + prediction[2] * 0.3
            
            if current_yield > best_yield:
                best_yield = current_yield
                best_params = candidate
                
        return best_params, best_yield

# Usage example
sim = CannabisGrowthSimulator()
optimizer = CannabisGrowthOptimizer(sim)

# Generate and train on simulated data
X, y = optimizer.generate_training_data(num_samples=5000)
optimizer.train_predictive_model(X, y)

# Find optimal parameters
best_params, best_yield = optimizer.optimize_parameters(num_iterations=1000)
print(f"Optimal parameters: {best_params}")
print(f"Predicted yield: {best_yield:.2f} (Biomass: {best_yield[1]:.2f}kg, Cannabinoids: {best_yield[2]:.1f}%)")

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

