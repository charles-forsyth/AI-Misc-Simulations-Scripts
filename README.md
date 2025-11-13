# Project Overview

This directory contains a collection of Python scripts for various AI and simulation tasks. The scripts cover a range of topics, including weather forecasting, ecosystem simulation, reinforcement learning for game AI, cannabis growth optimization, and HPC job scheduling.

## Key Scripts and Technologies

### Weather Forecasting

*   **`weather_data_scanner_cli.py`**, **`weather_data_scanner_basic.py`**, **`weather_data_scanner_gui.py`**: These scripts use a `RandomForestRegressor` model from `scikit-learn` to scan and predict future temperatures based on historical weather data.
    *   **`weather_data_scanner_gui.py`** includes a graphical user interface (GUI) built with `Tkinter` for interactive data analysis and visualization.
    *   **Dependencies**: `pandas`, `numpy`, `scikit-learn`, `tkinter`, `matplotlib`, `seaborn`.

### Ecosystem Simulation

*   **`ecosystem_sim.py`**: A text-based simulation of a simple ecosystem with plants, herbivores, and carnivores. It models population dynamics over time.
    *   **Dependencies**: `random`, `time`, `copy`.

### Game AI Simulation

*   **`link-sim.py`**: A React component for a "Legend of Zelda" style game. It uses a Q-table for reinforcement learning to control the player's movement.
    *   **Note**: This is a Javascript/React file and not a Python script.
    *   **Dependencies**: `react`.

### Plant Growth Optimization

*   **`rl-plant-sim.py`**, **`rl-plant-sim2.py`**, **`rl-plant-sim3.py`**, **`rl-plant-sim4.py`**: These scripts simulate the growth of a cannabis plant and use a hybrid LSTM-GRU neural network built with `TensorFlow/Keras` to optimize growth parameters.
    *   The goal is to find the optimal conditions (pH, nutrients, light, CO2) to maximize yield (biomass and cannabinoid content).
    *   **`rl-plant-sim4.py`** includes command-line arguments to adjust the optimization objective.
    *   **Dependencies**: `numpy`, `tensorflow`, `scikit-learn`.

### HPC Scheduling Simulation

*   **`sim.py`**, **`sim2.py`**: These scripts simulate a High-Performance Computing (HPC) job scheduler using Q-learning.
    *   They include a `Tkinter` GUI with `matplotlib` charts to visualize the simulation, including queue size, average wait time, and CPU usage.
    *   **`sim2.py`** provides a more detailed GUI with information about jobs in the queue and the status of compute nodes.
    *   **Dependencies**: `tkinter`, `matplotlib`.

## HTML/JavaScript Simulations

This project also includes a variety of interactive simulations built with HTML, CSS, and JavaScript. These can be opened directly in a web browser.

| File Path | AI Summary |
| :--- | :--- |
| `Simulations/drive-sim.html` | A simple driving simulator where the player controls a car on a road, avoiding going off-road. The scenery (trees, clouds) moves to create an illusion of movement. |
| `Simulations/ga-maze.html` | A feature-filled webpage with parallax effects, a gallery, and a contact form. It is not a simulation. |
| `Simulations/galaga-q-l.html` | A "Galaga" style game that uses Q-learning to control the player's ship. The AI learns to shoot at aliens and avoid being hit. |
| `Simulations/galaga-top-score-ai.html` | An auto-playing "Galaga" style game with an AI that controls the player's ship. It includes a top score list. |
| `Simulations/galaga-top-score.html` | An auto-playing "Galaga" style game with an AI that controls the player's ship. It includes a top score list. |
| `Simulations/galaga.html` | An auto-playing "Galaga" style game with an AI that controls the player's ship. |
| `Simulations/galaxy.html` | A 3D galaxy simulation using Three.js. It generates a spiral galaxy with stars and distant galaxies. |
| `Simulations/hpc-sim.html` | A visual simulation of a High-Performance Computing (HPC) workflow, showing jobs moving through a campus cluster. |
| `Simulations/island-sim.html` | A 3D simulation of a low-poly floating island with trees, animals, and clouds, built with Three.js. |
| `Simulations/link-sim.html` | A "Legend of Zelda" style game where the player is controlled by a Q-learning AI. The AI learns to navigate the world, collect items, and avoid enemies. |
| `Simulations/lorawan-vis.html` | A visualization tool for LoRaWAN sensor range on a map. Users can add sensors and see their coverage based on the environment. |
| `Simulations/lorawan-vis2.html` | An enhanced LoRaWAN network visualization tool with a UCR-themed interface. It allows adding sensors and gateways to a map to visualize coverage. |
| `Simulations/lorawan-vis3.html` | A further enhanced LoRaWAN network visualization tool with more information about LoRaWAN technology and coverage radii. |
| `Simulations/nailssim1.html` | A placeholder file. |
| `Simulations/nailssim2.html` | A real-time webcam nail simulator that uses MediaPipe for hand tracking and Three.js to overlay different nail polish styles on the user's fingernails. |
| `Simulations/rl-maze.html` | A reinforcement learning simulation where a mouse learns to navigate a maze to find the target. |
| `Simulations/simcolor.html` | A WebGL fluid simulation that creates colorful, interactive patterns that respond to mouse movement. |
| `Simulations/snake copy.html` | A competitive "Snake" game where two AI-controlled snakes compete to eat berries and grow longer, with the addition of obstacles and power-ups. |
| `Simulations/snake.html` | A competitive "Snake" game where two AI-controlled snakes compete to eat berries and grow longer, while avoiding obstacles. |
| `Simulations/spy-hunter1.html` | A "Spy Hunter" style game with a 4-directional AI that controls the player's car to chase and shoot enemies. |
| `Simulations/spy-hunter2.html` | An enhanced "Spy Hunter" style game with more complex AI behavior, including ramming enemies from below, power-ups, and a helicopter boss. |
| `Simulations/yo.html` | A research computing dashboard with a UI for managing researchers, projects, labs, and resources. It includes charts for visualizing data. |
| `Zelda_Simulations/dungeon42.html` | A "Dungeon Hero" game where a reinforcement learning agent learns to navigate a dungeon, fight monsters, and reach a boss. |
| `Zelda_Simulations/rl-dungeon-big-2.html` | A "Dungeon Hero" game with a large, procedurally generated dungeon in the style of old-school D&D maps. |
| `Zelda_Simulations/rl-dungeon-big-3.html` | An 80s arcade-style "Dungeon Hero" game with a large, procedurally generated dungeon. |
| `Zelda_Simulations/rl-dungeon-big.html` | A "Dungeon Hero" game with a large, structured dungeon composed of a grid of rooms and corridors. |
| `Zelda_Simulations/rl-dungeon-monsters.html` | A "Dungeon Hero" game that introduces monsters that the reinforcement learning agent must learn to fight. |
| `Zelda_Simulations/rl-dungeon.html` | A "Dungeon Hero" game where a reinforcement learning agent learns to navigate a dungeon to reach a boss. |
| `Zelda_Simulations/rlgem25.html` | A 3D dodge game built with Three.js, where a reinforcement learning agent learns to avoid falling obstacles. It includes sound effects and the ability to save/load the learning state. |
| `Zelda_Simulations/z.html` | A "Zelda"-inspired quest game where the player must defeat enemies to collect keys and unlock a door to win. |
| `Zelda_Simulations/z2.html` | A "Zelda"-inspired quest game that uses Q-learning to control the player character. |
| `Zelda_Simulations/zelda.html` | A self-playing "Zelda" style game where an AI-controlled Link navigates a multi-room dungeon, fights enemies, and progresses towards a boss. |
| `Zelda_Simulations/zelda2.html` | An enhanced self-playing "Zelda" style game with a larger dungeon, more complex AI logic (including seeking a fountain to heal), and a key-collecting objective. |
| `Zelda_Simulations/zelda3.html` | A further enhanced self-playing "Zelda" style game with more complex AI behavior, including seeking a fountain to heal, and a key-collecting objective. |
| `Zelda_Simulations/zelda4.html` | A self-playing "Zelda" style game with a large, 8-room dungeon, where the AI must collect keys to unlock the boss room. |
| `Zelda_Simulations/zelda5.html` | A self-playing "Zelda" style game with a large, 8-room dungeon, where the AI must collect keys to unlock the boss room. |
| `Zelda_Simulations/ZeldaDungeon` | A binary file, likely a compiled game or asset. |

## Building and Running

As this is a collection of scripts rather than a single application, there is no central build process. The scripts can be run individually from the command line.

### Prerequisites

You will need to have Python 3 installed, along with the following libraries:

*   `pandas`
*   `numpy`
*   `scikit-learn`
*   `tensorflow`
*   `matplotlib`
*   `seaborn`

You can install these using pip:

```bash
pip install pandas numpy scikit-learn tensorflow matplotlib seaborn
```

### Running the Scripts

**Weather Forecasting:**

The forecasting scripts require a CSV file with historical weather data and a date for prediction.

```bash
python weather_data_scanner_cli.py <path_to_csv> <YYYY-MM-DD>
```

To run the GUI version:

```bash
python weather_data_scanner_gui.py <path_to_csv> <YYYY-MM-DD>
```

**Ecosystem Simulation:**

```bash
python ecosystem_sim.py
```

**Plant Growth Optimization:**

```bash
python rl-plant-sim4.py
```
You can also provide arguments to prioritize biomass or cannabinoid content:
```bash
# Prioritize cannabinoid content (80%)
python rl-plant-sim4.py -c 0.8

# Prioritize biomass (70%)
python rl-plant-sim4.py -b 0.7

# Balance both equally
python rl-plant-sim4.py --both
```

**HPC Scheduling Simulation:**

```bash
python sim.py
# or for the more detailed GUI
python sim2.py
```

## Development Conventions

The scripts are written in Python and follow standard Python conventions. The code is generally well-commented, and the scripts with GUIs are structured using classes. The reinforcement learning scripts use common libraries like `scikit-learn` and `tensorflow`.