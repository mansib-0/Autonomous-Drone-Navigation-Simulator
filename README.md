# Autonomous Drone Navigation Simulator

A fast 2D simulation environment built with Pygame and OpenAI Gym, demonstrating Reinforcement Learning (RL) for autonomous drone navigation.

## Features
- **Custom Gym Environment:** Defines a 2D space where a drone must navigate to randomly placed targets while avoiding boundaries.
- **Reinforcement Learning:** Uses Proximal Policy Optimization (PPO) via `Stable Baselines3` to train the drone.
- **Real-time Rendering:** Visualizes the agent's behavior during inference using `Pygame`.

## Installation

1. Clone the repository:
```bash
git clone https://github.com/mansib-0/Autonomous-Drone-Navigation-Simulator.git
cd Autonomous-Drone-Navigation-Simulator
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the simulation:
```bash
python main.py
```

The script will first train the PPO agent for a short period (5000 timesteps for demonstration purposes) and then open a Pygame window to render the autonomous navigation.
