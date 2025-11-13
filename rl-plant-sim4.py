import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, GRU, Bidirectional
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

# Set seed for reproducibility
seed_value = 42
os.environ['PYTHONHASHSEED'] = str(seed_value)
np.random.seed(seed_value)
tf.random.set_seed(seed_value)

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Completely suppress TensorFlow warnings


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
            'intensity': 8.0,  # 0-10 scale
            'photoperiod': 18  # hours/day
        }

        self.co2 = 9.0  # concentration level
        self.temperature = 25.0  # Celsius

        # Initialize growth factors
        self._setup_growth_factors()

    def _setup_growth_factors(self):
        """Initialize all growth modifiers and coefficients"""
        # Light spectrum efficiency
        self.light_efficiency = {
            'full': 1.0,
            'blue': 0.77,
            'red': 0.59,
            'green': 0.23
        }

        # Optimal ranges
        self.optimal = {
            'pH': (6.0, 7.0),
            'npk_veg': (3, 1, 2),
            'npk_flower': (1, 3, 2),
            'temp': (20, 30)
        }

    def calculate_growth_rate(self):
        """Calculate daily growth factor based on current conditions"""
        # pH factor (triangular function)
        pH = self.soil['pH']
        ph_factor = max(0, 1 - abs(pH - 6.5) / 0.5)

        # Nutrient availability
        target_npk = self.optimal['npk_flower'] if self.stage == 'flowering' else self.optimal['npk_veg']
        npk_balance = np.mean([min(a / b, 1) for a, b in zip(self.soil['npk'], target_npk)])

        # Light factor
        light_factor = min(self.light['intensity'], 8) / 8  # Intensity cap at 8
        light_factor *= self.light_efficiency[self.light['spectrum']]

        # CO2 factor (bell curve peaking at 9)
        co2_factor = np.exp(-0.5 * ((self.co2 - 9) / 3) ** 2)

        # Microbial factor
        microbe_factor = 0.5 + self.soil['microbial_activity'] * 0.5

        # Temperature factor
        temp = self.temperature
        temp_factor = 1 - abs(temp - 25) / 10 if 20 <= temp <= 30 else 0.5

        return ph_factor * npk_balance * light_factor * co2_factor * microbe_factor * temp_factor

    def simulate_day(self):
        """Advance simulation by one day"""
        growth_factor = self.calculate_growth_rate()

        # Stage-based growth
        if self.stage == 'vegetative':
            height_growth = 0.02 * growth_factor
            biomass_growth = 0.015 * growth_factor
            if self.days >= 30:
                self.stage = 'flowering'
                self.light['photoperiod'] = 12
        else:
            height_growth = 0.005 * growth_factor
            biomass_growth = 0.03 * growth_factor
            self.cannabinoid_content += 0.1 * growth_factor

        self.plant_height += height_growth
        self.biomass += biomass_growth
        self.days += 1

    def adjust_parameter(self, category, parameter, value):
        """Adjust simulation parameters"""
        if category == 'soil':
            self.soil[parameter] = value
        elif category == 'light':
            self.light[parameter] = value
        elif category == 'environment':
            setattr(self, parameter, value)
        self._setup_growth_factors()

    def get_status(self):
        """Return current plant status"""
        return {
            'days': self.days,
            'stage': self.stage,
            'height': round(self.plant_height, 2),
            'biomass': round(self.biomass, 3),
            'cannabinoids': round(self.cannabinoid_content, 1),
            'health': round(self.calculate_growth_rate() * 100, 1)
        }


class CannabisGrowthOptimizer:
    def __init__(self, simulation, biomass_importance=0.5, cannabinoid_importance=0.5):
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
        self.biomass_importance = biomass_importance
        self.cannabinoid_importance = cannabinoid_importance

    def _build_hybrid_model(self):
        """Build LSTM-GRU hybrid neural network"""
        model = Sequential([
            Bidirectional(LSTM(64, return_sequences=True), input_shape=(30, 6)),
            GRU(32),
            Dense(128, activation='relu'),
            Dense(64, activation='relu'),
            Dense(3)  # Predicts height, biomass, cannabinoids
        ])
        model.compile(optimizer='adam', loss='mse')
        return model

    def generate_training_data(self, num_samples=5000):
        """Generate simulated training data"""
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
        """Train the neural network on simulated data"""
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed_value)
        X_train = self.scaler.fit_transform(X_train.reshape(-1, 6)).reshape(-1, 30, 6)
        X_test = self.scaler.transform(X_test.reshape(-1, 6)).reshape(-1, 30, 6)

        self.model.fit(X_train, y_train,
                         epochs=100,
                         batch_size=32,
                         validation_data=(X_test, y_test))

    def optimize_parameters(self, num_iterations=1000):
        """Find optimal growth parameters using model predictions"""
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
                                     candidate['light_intensity'], candidate['co2']]] * 30)
            simulated = self.scaler.transform(simulated).reshape(1, 30, 6)
            prediction = self.model.predict(simulated)[0]

            # Optimize for biomass and cannabinoids
            current_yield = (prediction[1] * self.biomass_importance +
                             prediction[2] * self.cannabinoid_importance)

            if current_yield > best_yield:
                best_yield = current_yield
                best_params = candidate

        return best_params, best_yield


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optimize cannabis growth parameters.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("-c", "--cannabinoid", type=float,
                       help="Importance of cannabinoid content (0 to 1).  Biomass importance will be 1 - this value.")
    group.add_argument("-b", "--biomass", type=float,
                       help="Importance of biomass (0 to 1). Cannabinoid importance will be 1 - this value.")
    group.add_argument("--both", action='store_true',
                       help="Balance biomass and cannabinoid content (equal importance).")

    args = parser.parse_args()

    if args.cannabinoid is not None:
        if 0 <= args.cannabinoid <= 1:
            cannabinoid_importance = args.cannabinoid
            biomass_importance = 1 - args.cannabinoid
        else:
            print("Cannabinoid importance must be between 0 and 1.  Using default values.")
            biomass_importance = 0.5
            cannabinoid_importance = 0.5

    elif args.biomass is not None:
        if 0 <= args.biomass <= 1:
            biomass_importance = args.biomass
            cannabinoid_importance = 1 - args.biomass
        else:
            print("Biomass importance must be between 0 and 1.  Using default values.")
            biomass_importance = 0.5
            cannabinoid_importance = 0.5
    elif args.both:
        biomass_importance = 0.5
        cannabinoid_importance = 0.5
    else:
        # Default values if no arguments are provided
        biomass_importance = 0.5
        cannabinoid_importance = 0.5

    print("Starting cannabis growth optimization...")
    sim = CannabisGrowthSimulator()
    optimizer = CannabisGrowthOptimizer(sim, biomass_importance, cannabinoid_importance)

    print(f"Biomass Importance: {biomass_importance}")
    print(f"Cannabinoid Importance: {cannabinoid_importance}")

    # Generate and train on simulated data
    print("Generating training data...")
    X, y = optimizer.generate_training_data(num_samples=5000)

    print("Training model...")
    optimizer.train_predictive_model(X, y)

    # Find optimal parameters
    print("Optimizing parameters...")
    best_params, best_yield = optimizer.optimize_parameters(num_iterations=1000)

    print("\n=== OPTIMAL PARAMETERS ===")
    print(f"pH: {best_params['pH']:.2f}")
    print(f"NPK Ratio: {best_params['npk']}")
    print(f"Light Intensity: {best_params['light_intensity']:.1f}")
    print(f"CO₂ Level: {best_params['co2']:.1f}")

    # Validate with simulation
    print("\nRunning validation...")
    sim.__init__()
    sim.adjust_parameter('soil', 'pH', best_params['pH'])
    sim.adjust_parameter('soil', 'npk', best_params['npk'])
    sim.adjust_parameter('light', 'intensity', best_params['light_intensity'])
    sim.adjust_parameter('environment', 'co2', best_params['co2'])

    for _ in range(60):
        sim.simulate_day()

    print("\n=== FINAL RESULTS ===")
    print(f"Growth Days: {sim.days}")
    print(f"Final Height: {sim.plant_height:.2f}m")
    print(f"Final Biomass: {sim.biomass:.3f}kg")
    print(f"Cannabinoid Content: {sim.cannabinoid_content:.1f}%")

