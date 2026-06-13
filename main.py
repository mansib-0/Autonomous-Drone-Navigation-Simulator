import pygame
import numpy as np
import gym
from gym import spaces
from stable_baselines3 import PPO

# Custom 2D Drone Environment
class DroneEnv(gym.Env):
    def __init__(self):
        super(DroneEnv, self).__init__()
        self.width = 600
        self.height = 400
        self.action_space = spaces.Discrete(4) # 0: Up, 1: Down, 2: Left, 3: Right
        # Observation space: drone_x, drone_y, target_x, target_y
        self.observation_space = spaces.Box(low=np.array([0, 0, 0, 0]), 
                                            high=np.array([self.width, self.height, self.width, self.height]), 
                                            dtype=np.float32)
        
        self.drone_pos = [50, 50]
        self.target_pos = [500, 300]
        self.steps = 0
        self.max_steps = 500
        self.screen = None

    def reset(self):
        self.drone_pos = [np.random.randint(50, 200), np.random.randint(50, 350)]
        self.target_pos = [np.random.randint(400, 550), np.random.randint(50, 350)]
        self.steps = 0
        return np.array(self.drone_pos + self.target_pos, dtype=np.float32)

    def step(self, action):
        speed = 10
        if action == 0: self.drone_pos[1] -= speed # Up
        elif action == 1: self.drone_pos[1] += speed # Down
        elif action == 2: self.drone_pos[0] -= speed # Left
        elif action == 3: self.drone_pos[0] += speed # Right

        # Clip to boundaries
        self.drone_pos[0] = np.clip(self.drone_pos[0], 0, self.width)
        self.drone_pos[1] = np.clip(self.drone_pos[1], 0, self.height)

        # Calculate reward based on distance to target
        dist = np.linalg.norm(np.array(self.drone_pos) - np.array(self.target_pos))
        reward = -0.1 # Step penalty
        
        done = False
        if dist < 20: # Reached target
            reward = 100
            done = True
            
        self.steps += 1
        if self.steps >= self.max_steps:
            done = True
            
        obs = np.array(self.drone_pos + self.target_pos, dtype=np.float32)
        return obs, reward, done, {}

    def render(self, mode='human'):
        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption("Autonomous Drone Navigation Simulator")
            
        self.screen.fill((255, 255, 255)) # White background
        
        # Draw Target
        pygame.draw.circle(self.screen, (0, 255, 0), self.target_pos, 15)
        
        # Draw Drone
        pygame.draw.rect(self.screen, (255, 0, 0), pygame.Rect(self.drone_pos[0]-10, self.drone_pos[1]-10, 20, 20))
        
        pygame.display.flip()
        pygame.time.Clock().tick(30)

if __name__ == "__main__":
    print("Initializing environment...")
    env = DroneEnv()
    
    print("Building PPO Agent...")
    # Using a small Multi-Layer Perceptron policy
    model = PPO("MlpPolicy", env, verbose=1, learning_rate=0.001)
    
    print("Training Agent for 5000 timesteps... (This is a fast demo)")
    model.learn(total_timesteps=5000)
    
    print("Training complete. Watching agent perform...")
    obs = env.reset()
    for i in range(1000):
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)
        env.render()
        
        if done:
            obs = env.reset()
            
    pygame.quit()
