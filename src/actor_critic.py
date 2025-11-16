"""Importing typing and other dependencies"""
from typing import Tuple, List
import tensorflow as tf # type: ignore
import numpy as np

SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

class ActorCritic(tf.keras.Model):
    """Combined actor-critic network."""

    def __init__(
        self,
        num_actions: int,
        num_hidden_units: int):
        """Initialize."""
        super().__init__()

        self.common = tf.keras.layers.Dense(num_hidden_units, activation="relu")

        # actor network outputs action probabilities
        self.actor = tf.keras.Sequential([
            tf.keras.layers.Dense(num_hidden_units, activation="relu"),
            tf.keras.layers.Dense(num_actions)
        ])
        # critic network outputs the value of the state
        self.critic = tf.keras.Sequential([
            tf.keras.layers.Dense(num_hidden_units, activation="relu"),
            tf.keras.layers.Dense(1)
        ])

    def call(self, flat_inputs) -> Tuple[tf.Tensor, tf.Tensor]:
        """Forward pass through the network. 
        Note that observations in the environment are in the form of Dicts, 
        so they must be flattened before passing to the model."""

        x = self.common(flat_inputs)
        return self.actor(x), self.critic(x)


# Wrap Gym's `env.step` call as an operation in a TensorFlow function.
# This would allow it to be included in a callable TensorFlow graph.
# We have to pass the environment as input, but since Tf functions cannot
# take non-tensor inputs, we define nested functions:
def make_env_step(env):
    @tf.numpy_function(Tout=[tf.float32, tf.int32, tf.int32, tf.int32])
    def env_step(action: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns state, reward and done flag given an action."""

        observation, reward, done, truncated, _ = env.step(int(action))

        # observation is a Dict, so we need to convert it to a flat array
        observation_arr = np.concatenate([np.array(observation["agent"]),
                                        np.array(observation["target"])])
        observation_tf = tf.convert_to_tensor(observation_arr, dtype=tf.float32)
        return (observation_tf,
            np.array(reward, np.int32),
            np.array(done, np.int32),
            np.array(truncated, np.int32))
    return env_step


def run_episode(
    initial_state: tf.Tensor,
    model: tf.keras.Model,
    max_steps: int, env) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    """Runs a single episode to collect training data."""

    # initialize TensorArrays to store actions, values and rewards
    # these will be used to compute the loss later
    action_probs = tf.TensorArray(dtype=tf.float32, size=0, dynamic_size=True)
    values = tf.TensorArray(dtype=tf.float32, size=0, dynamic_size=True)
    rewards = tf.TensorArray(dtype=tf.int32, size=0, dynamic_size=True)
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
        env_step = make_env_step(env)
        state, reward, done, truncated = env_step(action)
        state.set_shape(initial_state.shape)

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
        # ensure shape is preserved for tf graph tracing
        discounted_sum.set_shape(discounted_sum_shape)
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
    optimizer: tf.keras.optimizers.Optimizer,
    gamma: float,
    max_steps_per_episode: int, env) -> tf.Tensor:
    """Runs a model training step: runs an episode, gets expected returns, 
    computes loss, computes and applies gradients. Returns episode reward."""

    with tf.GradientTape() as tape:

        # Run the model for one episode to collect training data
        action_probs, values, rewards = run_episode(
            initial_state, model, max_steps_per_episode, env)

        # Calculate the expected returns
        returns = get_expected_return(rewards, gamma, standardize=False)

        # Convert to appropriate TF tensor shapes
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
    max_steps: int, env) -> List[Tuple[int, int]]:
    """Runs a single episode to collect the trajectory of the agent."""

    initial_state, _ = env.reset()
    initial_state_arr = np.concatenate([np.array(initial_state["agent"]),
                                        np.array(initial_state["target"])])
    initial_state_flat = tf.constant(initial_state_arr, dtype=tf.float32)
    initial_state_shape = initial_state_flat.shape
    state = initial_state_flat
    target = initial_state_flat[2:]

    trajectory = [tuple(initial_state["agent"])]

    for _ in tf.range(max_steps):
        state = tf.expand_dims(state, 0)
        action_logits_t, _ = model(state)
        action = tf.random.categorical(action_logits_t, 1)[0, 0]
        env_step = make_env_step(env)
        state, _, done, truncated = env_step(action)
        state.set_shape(initial_state_shape)
        trajectory.append(tuple(state.numpy()[:2]))
        if tf.cast(done, tf.bool) or tf.cast(truncated, tf.bool):
            break
    return trajectory, target.numpy()
