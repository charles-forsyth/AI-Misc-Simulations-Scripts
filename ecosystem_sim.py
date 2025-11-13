import random
import time
import copy # Needed for safe iteration while modifying lists

# --- Configuration ---
INITIAL_PLANTS = 100
INITIAL_HERBIVORES = 20
INITIAL_CARNIVORES = 5

SIMULATION_STEPS = 100 # Number of time steps to simulate
GRID_SIZE = 10 # Not used spatially, but could represent resource density limit
PLANT_GROWTH_RATE = 15 # How many new plants appear each step (up to max)
MAX_PLANTS = 250 # Carrying capacity for plants

# --- Base Organism Class ---
class Organism:
    """Base class for all organisms in the ecosystem."""
    def __init__(self, energy, max_age, reproduction_cost, energy_gain_on_reproduce):
        self.age = 0
        self.energy = energy
        self.max_age = max_age
        self.reproduction_cost = reproduction_cost
        self.energy_gain_on_reproduce = energy_gain_on_reproduce # Energy child starts with
        self.alive = True

    def live_one_step(self, ecosystem):
        """Represents one time step of living."""
        if not self.alive:
            return None # No action if already dead

        self.age += 1
        self.energy -= 1 # Basic metabolic cost

        # Check for death conditions
        if self.energy <= 0 or self.age > self.max_age:
            self.die(ecosystem)
            return None

        # Attempt reproduction
        child = self.try_reproduce()
        return child # Return child organism if reproduction occurs, else None

    def try_reproduce(self):
        """Attempt to reproduce if conditions are met."""
        # Placeholder: Needs species-specific logic and probability
        return None

    def die(self, ecosystem):
        """Mark the organism as dead."""
        # print(f"{type(self).__name__} died.") # Optional: Log deaths
        self.alive = False
        # Note: Actual removal from ecosystem list happens in the main loop

    def __str__(self):
        return f"{type(self).__name__}(E:{self.energy}, A:{self.age})"

# --- Plant Species ---
class Plant(Organism):
    """Stationary organism that provides energy."""
    def __init__(self):
        # Plants don't age out or reproduce actively in this simple model
        # Their population is managed by the ecosystem's growth rate
        super().__init__(energy=5, max_age=999, reproduction_cost=0, energy_gain_on_reproduce=0)

    def live_one_step(self, ecosystem):
        # Plants don't have active behaviour per step in this model
        # They just exist to be eaten or removed if ecosystem clears them
        pass # No aging, energy loss, or reproduction for individual plants here

    def try_reproduce(self):
        return None # Managed by ecosystem growth

    def die(self, ecosystem):
         # Overriding die to prevent accidental logging if needed
        self.alive = False

# --- Herbivore Species ---
class Herbivore(Organism):
    """Eats Plants."""
    def __init__(self, energy=20, max_age=50, reproduction_cost=15, energy_gain_on_reproduce=10):
        super().__init__(energy, max_age, reproduction_cost, energy_gain_on_reproduce)
        self.energy_from_plant = 8 # Energy gained per plant eaten

    def live_one_step(self, ecosystem):
        # Call parent method for aging, metabolism, death check
        child = super().live_one_step(ecosystem)
        if not self.alive:
            return None

        # Try to eat
        self.eat(ecosystem)

        return child # Return potential child from parent method

    def eat(self, ecosystem):
        """Attempt to find and eat a plant."""
        eaten = ecosystem.consume_resource(Plant)
        if eaten:
            self.energy += self.energy_from_plant
            # print(f"Herbivore ate a plant. E: {self.energy}") # Optional log

    def try_reproduce(self):
        """Reproduce if energy is high enough, with some probability."""
        if self.energy > self.reproduction_cost + 10 and random.random() < 0.2: # Example threshold & probability
            self.energy -= self.reproduction_cost
            # print(f"Herbivore reproduced!") # Optional log
            return Herbivore(energy=self.energy_gain_on_reproduce)
        return None

# --- Carnivore Species ---
class Carnivore(Organism):
    """Eats Herbivores."""
    def __init__(self, energy=50, max_age=70, reproduction_cost=40, energy_gain_on_reproduce=25):
        super().__init__(energy, max_age, reproduction_cost, energy_gain_on_reproduce)
        self.energy_from_herbivore = 30 # Energy gained per herbivore eaten

    def live_one_step(self, ecosystem):
         # Call parent method for aging, metabolism, death check
        child = super().live_one_step(ecosystem)
        if not self.alive:
            return None

        # Try to eat
        self.eat(ecosystem)

        return child # Return potential child from parent method

    def eat(self, ecosystem):
        """Attempt to find and eat a herbivore."""
        prey = ecosystem.consume_resource(Herbivore)
        if prey:
            self.energy += self.energy_from_herbivore
            # print(f"Carnivore ate a herbivore. E: {self.energy}") # Optional log

    def try_reproduce(self):
        """Reproduce if energy is high enough, with some probability."""
        if self.energy > self.reproduction_cost + 20 and random.random() < 0.1: # Example threshold & probability
            self.energy -= self.reproduction_cost
            # print(f"Carnivore reproduced!") # Optional log
            return Carnivore(energy=self.energy_gain_on_reproduce)
        return None


# --- Ecosystem Class ---
class Ecosystem:
    """Manages the environment, resources, and organisms."""
    def __init__(self, width, height, initial_plants, initial_herbivores, initial_carnivores):
        # self.width = width # Not used in this version
        # self.height = height # Not used in this version
        self.organisms = []
        self.resources = {Plant: []} # Store plants separately for easy access/growth

        # Initial population
        for _ in range(initial_plants):
             self.resources[Plant].append(Plant())
        for _ in range(initial_herbivores):
            self.organisms.append(Herbivore())
        for _ in range(initial_carnivores):
            self.organisms.append(Carnivore())

        self.plant_growth_rate = PLANT_GROWTH_RATE
        self.max_plants = MAX_PLANTS

        self.current_step = 0

    def grow_plants(self):
        """Add new plants based on growth rate, up to the maximum."""
        num_plants = len(self.resources[Plant])
        new_growth = min(self.plant_growth_rate, self.max_plants - num_plants)
        if new_growth < 0: new_growth = 0 # Ensure we don't add negative plants

        for _ in range(new_growth):
            self.resources[Plant].append(Plant())

    def consume_resource(self, resource_type):
        """Finds and removes one instance of a resource type, returning it."""
        target_list = None
        is_plant = False

        if resource_type == Plant:
             target_list = self.resources[Plant]
             is_plant = True
        elif resource_type == Herbivore:
             # Find living herbivores in the main organisms list
             herbivores = [org for org in self.organisms if isinstance(org, Herbivore) and org.alive]
             if herbivores:
                 target = random.choice(herbivores)
                 target.die(self) # Mark the herbivore as dead
                 return target # Return the consumed herbivore instance
             else:
                 return None # No herbivores available
        # Add other prey types here if needed (e.g., Carnivore eats Carnivore)
        else:
            return None # Unknown resource type

        # --- Handling for Plants (if resource_type was Plant) ---
        if is_plant and target_list:
            plant_to_eat = target_list.pop(random.randrange(len(target_list))) # Remove random plant
            plant_to_eat.die(self) # Mark it as 'not alive' though it's already removed
            return plant_to_eat # Return the consumed plant instance
        else:
            return None # No plants available


    def run_simulation_step(self):
        """Runs one step of the simulation for all organisms."""
        self.current_step += 1
        print(f"\n--- Step {self.current_step} ---")

        # 1. Grow Plants (Resources regenerate first)
        self.grow_plants()

        # 2. Process Organisms (Eating, Aging, Reproducing, Dying)
        newly_born = []
        # Use copy.copy to iterate safely while potentially modifying self.organisms via prey death
        organisms_this_step = copy.copy(self.organisms)
        random.shuffle(organisms_this_step) # Randomize order of action

        for org in organisms_this_step:
            if org.alive: # Only process living organisms
                child = org.live_one_step(self)
                if child:
                    newly_born.append(child)

        # 3. Update Organism List: Remove dead, add newborn
        # Remove dead organisms (marked by org.alive == False)
        # This includes those that died of age/starvation AND those eaten
        self.organisms = [org for org in self.organisms if org.alive]

        # Add newborn organisms
        self.organisms.extend(newly_born)

        # 4. Print status
        self.report_status()
        time.sleep(0.1) # Slow down simulation slightly for readability

    def report_status(self):
        """Prints the current count of each species."""
        plant_count = len(self.resources[Plant])
        herbivore_count = sum(1 for org in self.organisms if isinstance(org, Herbivore))
        carnivore_count = sum(1 for org in self.organisms if isinstance(org, Carnivore))
        print(f"Plants: {plant_count}, Herbivores: {herbivore_count}, Carnivores: {carnivore_count}")
        # Optional: Print detailed energy levels
        # print([str(o) for o in self.organisms])


    def simulate(self, num_steps):
        """Runs the simulation for a given number of steps."""
        print("--- Initial State ---")
        self.report_status()
        for _ in range(num_steps):
            self.run_simulation_step()
            # Check for extinction
            herb_count = sum(1 for org in self.organisms if isinstance(org, Herbivore))
            carn_count = sum(1 for org in self.organisms if isinstance(org, Carnivore))
            if herb_count == 0 and carn_count == 0:
                print("\n--- Simulation End: All mobile animals extinct. ---")
                break
            if len(self.resources[Plant]) == 0 and herb_count == 0:
                 print("\n--- Simulation End: Plants and Herbivores extinct. ---")
                 break

        print("\n--- Simulation Complete ---")
        self.report_status()


# --- Main Execution ---
if __name__ == "__main__":
    # Create the ecosystem
    ecosystem = Ecosystem(
        width=GRID_SIZE,
        height=GRID_SIZE,
        initial_plants=INITIAL_PLANTS,
        initial_herbivores=INITIAL_HERBIVORES,
        initial_carnivores=INITIAL_CARNIVORES
    )

    # Run the simulation
    ecosystem.simulate(SIMULATION_STEPS)
