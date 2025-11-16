import tensorflow as tf
from tensorflow import keras
from typing import Tuple, Any, List, Sequence, Dict
import numpy as np

seed = 42
tf.random.set_seed(seed)
np.random.seed(seed)

class ActorCritic(keras.Model):
  """Combined actor-critic network."""

  def __init__(
      self,
      num_actions: int,
      num_hidden_units: int):
    """Initialize."""
    super().__init__()

    self.common = keras.layers.Dense(num_hidden_units, activation="relu")

    # actor network outputs action probabilities
    self.actor = keras.Sequential([
        keras.layers.Dense(num_hidden_units, activation="relu"),
        keras.layers.Dense(num_actions)
    ])
    # critic network outputs the value of the state
    self.critic = keras.Sequential([
        keras.layers.Dense(num_hidden_units, activation="relu"),
        keras.layers.Dense(1)
    ])

  def call(self, flat_inputs) -> Tuple[tf.Tensor, tf.Tensor]:
    """Forward pass through the network. 
    Note that observations in the environment are in the form of Dicts, 
    so they must be flattened before passing to the model."""

    x = self.common(flat_inputs)
    return self.actor(x), self.critic(x)
  

# Wrap Gym's `env.step` call as an operation in a TensorFlow function.
# This would allow it to be included in a callable TensorFlow graph.
@tf.numpy_function(Tout=[tf.float32, tf.int32, tf.int32, tf.int32])
def env_step(action: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Returns state, reward and done flag given an action."""

  observation, reward, done, truncated, info = env.step(int(action))

  # observation is a Dict, so we need to convert it to a flat array
  observation_arr = np.concatenate([np.array(observation["agent"]), np.array(observation["target"])])

  return (observation_arr.astype(np.float32),
          np.array(reward, np.int32),
          np.array(done, np.int32),
          np.array(truncated, np.int32))


def run_episode(
    initial_state: tf.Tensor,
    model: tf.keras.Model,
    max_steps: int) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
  """Runs a single episode to collect training data."""

  # initialize TensorArrays to store actions, values and rewards
  # these will be used to compute the loss later 
  action_probs = tf.TensorArray(dtype=tf.float32, size=0, dynamic_size=True)
  values = tf.TensorArray(dtype=tf.float32, size=0, dynamic_size=True)
  rewards = tf.TensorArray(dtype=tf.int32, size=0, dynamic_size=True)
  
  initial_state_shape = initial_state.shape
  state = initial_state

  for t in tf.range(max_steps):
    # Convert state into a batched tensor (batch size = 1)
    state = tf.expand_dims(state, 0)

    # Run the model and to get action probabilities and critic value
    action_logits_t, value = model(state)

    # Sample next action from the action probability distribution
    action = tf.random.categorical(action_logits_t, 1)[0, 0]
    action_probs_t = tf.nn.softmax(action_logits_t)

    # Store critic values
    values = values.write(t, tf.squeeze(value))

    # Store log probability of the action chosen
    action_probs = action_probs.write(t, action_probs_t[0, action])

    # Apply action to the environment to get next state and reward
    state, reward, done, truncated = env_step(action)
    state.set_shape(initial_state_shape)

    # Store reward
    rewards = rewards.write(t, reward)

    # stop episode if agent reaches target, else it will run until max_steps
    if tf.cast(done, tf.bool) or tf.cast(truncated, tf.bool):
      break

  action_probs = action_probs.stack()
  values = values.stack()
  rewards = rewards.stack()

  return action_probs, values, rewards


def get_expected_return(
    rewards: tf.Tensor,
    gamma: float,
    standardize: bool = True) -> tf.Tensor:
  """Compute expected returns per timestep."""

  n = tf.shape(rewards)[0]
  returns = tf.TensorArray(dtype=tf.float32, size=n)

  # Start from the end of `rewards` and accumulate reward sums
  # into the `returns` array
  # the returns array is reversed first 
  rewards = tf.cast(rewards[::-1], dtype=tf.float32)
  discounted_sum = tf.constant(0.0) 
  discounted_sum_shape = discounted_sum.shape
  for i in tf.range(n):
    reward = rewards[i]
    discounted_sum = reward + gamma * discounted_sum
    discounted_sum.set_shape(discounted_sum_shape) # ensures shape is preserved for tf graph tracing
    returns = returns.write(i, discounted_sum)
  returns = returns.stack()[::-1]

  if standardize:
    eps = np.finfo(np.float32).eps.item()
    returns = ((returns - tf.math.reduce_mean(returns)) /
               (tf.math.reduce_std(returns) + eps))

  return returns


def compute_loss(
    action_probs: tf.Tensor,
    values: tf.Tensor,
    returns: tf.Tensor) -> tf.Tensor:
  """Computes the combined Actor-Critic loss."""

  advantage = returns - values

  action_log_probs = tf.math.log(action_probs)
  actor_loss = -tf.math.reduce_sum(action_log_probs * advantage)

  huber_loss = tf.keras.losses.Huber(reduction=tf.keras.losses.Reduction.SUM)

  critic_loss = huber_loss(values, returns)

  return actor_loss + critic_loss


@tf.function
def train_step(
    initial_state: tf.Tensor,
    model: tf.keras.Model,
    optimizer: tf.keras.optimizers,
    gamma: float,
    max_steps_per_episode: int) -> tf.Tensor:
  """Runs a model training step: runs an episode, gets expected returns, 
  computes loss, computes and applies gradients. Returns episode reward."""

  with tf.GradientTape() as tape:

    # Run the model for one episode to collect training data
    action_probs, values, rewards = run_episode(
        initial_state, model, max_steps_per_episode)

    # Calculate the expected returns
    returns = get_expected_return(rewards, gamma, standardize=False)

    # Convert training data to appropriate TF tensor shapes
    action_probs, values, returns = [
        tf.expand_dims(x, 1) for x in [action_probs, values, returns]]

    # Calculate the loss values to update our network
    loss = compute_loss(action_probs, values, returns)

  # Compute the gradients from the loss
  grads = tape.gradient(loss, model.trainable_variables)

  # Apply the gradients to the model's parameters
  optimizer.apply_gradients(zip(grads, model.trainable_variables))

  episode_reward = tf.math.reduce_sum(rewards)

  return episode_reward, loss

def episode_trajectory(
    model: tf.keras.Model,
    max_steps: int) -> List[Tuple[int, int]]:
  """Runs a single episode to collect the trajectory of the agent."""

  initial_state, _ = env.reset()      
  initial_state_arr = np.concatenate([np.array(initial_state["agent"]), np.array(initial_state["target"])])
  initial_state_flat = tf.constant(initial_state_arr, dtype=tf.float32)
  initial_state_shape = initial_state_flat.shape
  state = initial_state_flat
  target = initial_state_flat[2:]

  trajectory = [tuple(initial_state["agent"])]

  for t in tf.range(max_steps):
    state = tf.expand_dims(state, 0)
    action_logits_t, _ = model(state)
    action = tf.random.categorical(action_logits_t, 1)[0, 0]
    state, _, done, truncated = env_step(action)
    state.set_shape(initial_state_shape)
    trajectory.append(tuple(state.numpy()[:2]))  
    if tf.cast(done, tf.bool) or tf.cast(truncated, tf.bool):
      break
  return trajectory, target.numpy()


if __name__ == "__main__":
  import gymnasium as gym
  import simple_maze 
  import collections, statistics
  import tqdm
  import matplotlib.pyplot as plt

  min_episodes_criterion = 500
  max_episodes = 500
  max_steps_per_episode = 500

  env = gym.make("MorrisMaze-v0", size=20, max_episode_steps=max_steps_per_episode)
  model = ActorCritic(num_actions=env.action_space.n, num_hidden_units=64)
  learn_rate = 0.0001
  optimizer = tf.keras.optimizers.Adam(learning_rate=learn_rate)
  gamma = 0.96


  # Keep the last episodes reward
  episodes_reward: collections.deque = collections.deque(maxlen=min_episodes_criterion)
  losses = []
  t = tqdm.trange(max_episodes)
  for i in t:
      initial_state, info = env.reset()

      # since initial_state is a Dict, we need to flatten it
      initial_state_arr = np.concatenate([np.array(initial_state["agent"]), np.array(initial_state["target"])])
      initial_state_flat = tf.constant(initial_state_arr, dtype=tf.float32)

      # Run a training step
      episode_reward, episode_loss = train_step(
          initial_state_flat, model, optimizer, gamma, max_steps_per_episode)
      episode_reward = int(episode_reward)

      # Keep track of rewards, loss and running average
      episodes_reward.append(episode_reward)
      losses.append(float(episode_loss))
      running_reward = statistics.mean(episodes_reward)
      t.set_postfix(
          episode_reward=episode_reward, running_reward=running_reward)

      # Show the average episode reward and trajectory 
      if i % 50 == 0:
        print(f'Episode {i}: average reward: {running_reward}')

      if i % 100 == 0:
        trajectory, target = episode_trajectory(model, max_steps_per_episode)
        plt.plot(*zip(*trajectory))
        plt.scatter(target[0], target[1], marker='*', color='red', s=200)
        plt.scatter(trajectory[0][0], trajectory[0][1], marker='*', color='green', s=200)
        plt.title(f"Episode {i} trajectory")
        plt.show()

      if i >= min_episodes_criterion:
        break
  
  plt.plot(list(range(max_episodes)), episodes_reward)
  plt.xlabel("Episode")
  plt.ylabel("Episode Reward")
  plt.title("Episode Reward vs Number of Episodes")
  plt.show()

  plt.plot(list(range(max_episodes)), losses)
  plt.xlabel("Episode")
  plt.ylabel("Loss")
  plt.title("Loss vs Number of Episodes")
  plt.show()

  print(f'\nSolved at episode {i}: average reward: {running_reward:.2f}!')


