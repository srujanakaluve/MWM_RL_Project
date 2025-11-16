""" Defining the environment and related functions """
from typing import Optional
import numpy as np
import gymnasium as gym
from gymnasium.utils.env_checker import check_env

class MorrisMazeEnv(gym.Env):
    """ This class models the MWM """

    def __init__(self, size: int = 5, max_steps: int = 200):
        # initialize size of the grid, maximum number of steps per episode, step count
        self.size = size
        self.max_steps = max_steps
        self.step_count = 0

        # Initialize positions - will be set randomly in reset()
        # Using -1,-1 as "uninitialized" state
        self._agent_location = np.array([-1, -1], dtype=np.int32)
        self._target_location = np.array([-1, -1], dtype=np.int32)

        # Define what the agent can observe
        # Dict space gives us structured, human-readable observations
        self.observation_space = gym.spaces.Dict(
            {
                "agent": gym.spaces.Box(0, size - 1, shape=(2,), dtype=int),   # [x, y] coordinates
                "target": gym.spaces.Box(0, size - 1, shape=(2,), dtype=int),  # [x, y] coordinates
            }
        )

        # Define what actions are available
        self.action_space = gym.spaces.Discrete(8)

        # Map action numbers to actual movements on the grid
        # This makes the code more readable than using raw numbers
        self._action_to_direction = {
            0: np.array([1, 0]),   # Move right (positive x)
            1: np.array([0, 1]),   # Move up (positive y)
            2: np.array([-1, 0]),  # Move left (negative x)
            3: np.array([0, -1]),  # Move down (negative y)
            4: np.array([1, 1]),   # Move right-up (positive x, positive y)
            5: np.array([-1, 1]),  # Move left-up (negative x, positive y)
            6: np.array([1, -1]),  # Move right-down (positive x, negative y)
            7: np.array([-1, -1]), # Move left-down (negative x, negative y)
        }


    def _get_obs(self):
        """Convert internal state to observation format.

        Returns:
            dict: Observation with agent and target positions
        """
        return {"agent": self._agent_location, "target": self._target_location}


    def _get_info(self):
        """Compute auxiliary information for debugging.

        Returns:
            dict: Info with distance between agent and target
        """
        return {
            "distance": np.linalg.norm(
                self._agent_location - self._target_location, ord=1
            )
        }


    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        """Start a new episode.

        Args:
            seed: Random seed for reproducible episodes
            options: Additional configuration (unused in this example)

        Returns:
            tuple: (observation, info) for the initial state
        """
        # IMPORTANT: Must call this first to seed the random number generator
        super().reset(seed=seed)

        # Randomly place the agent anywhere on the grid
        self._agent_location = self.np_random.integers(0, self.size, size=2, dtype=int)

        # Randomly place target, ensuring it's different from agent position
        self._target_location = self._agent_location
        while np.array_equal(self._target_location, self._agent_location):
            self._target_location = self.np_random.integers(
                0, self.size, size=2, dtype=int)

        # reset the step count too
        self.step_count = 0

        observation = self._get_obs()
        info = self._get_info()

        return observation, info


    def step(self, action):
        """Execute one timestep within the environment.

        Args:
            action: The action to take (0-7 for directions)

        Returns:
            tuple: (observation, reward, terminated, truncated, info)
        """

        # Map the discrete action (0-7) to a movement direction
        direction = self._action_to_direction[action]

        # Update agent position, ensuring it stays within grid bounds
        # np.clip prevents the agent from walking off the edge
        self._agent_location = np.clip(
            self._agent_location + direction, 0, self.size - 1)

        # increment step count
        self.step_count += 1

        # Check if agent reached the target or spisode is truncated
        terminated = np.array_equal(self._agent_location, self._target_location)
        truncated = self.step_count >= self.max_steps

        # Simple reward structure: +1 for reaching target, 0 otherwise
        # Alternative: could give small negative rewards for each step to encourage efficiency
        # distance = np.linalg.norm(self._agent_location - self._target_location)
        reward = 1 if terminated else 0    #-0.1 * distance

        observation = self._get_obs()
        info = self._get_info()

        return observation, reward, terminated, truncated, info

def check_and_test_env(env):
    """Utility function to check and test the environment."""
    try:
        check_env(env)
        print("Environment passes all checks!")

    # generic Exception to catch all possible issues during checking
    except Exception as e:
        print(f"Environment has issues: {e}")

    obs, _ = env.reset(seed=42)  # Use seed for reproducible testing
    print(f"Starting position - Agent: {obs['agent']}, Target: {obs['target']}")

    # Test each action type
    actions = [0, 1, 2, 3, 4, 5, 6, 7]  # right, up, left, down
    for action in actions:
        old_pos = obs['agent'].copy()
        obs, reward, _, _, _ = env.step(action)
        new_pos = obs['agent']
        print(f"Action {action}: {old_pos} -> {new_pos}, reward={reward}")

gym.register(
    id="MorrisMaze-v0",
    entry_point="src.simple_maze:MorrisMazeEnv",
)


if __name__ == "__main__":

    env = gym.make("MorrisMaze-v0", size=10, max_episode_steps=50)
    print(env.unwrapped.size)
    check_and_test_env(env.unwrapped)
    env.close()
