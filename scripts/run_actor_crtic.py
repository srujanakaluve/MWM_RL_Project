"""Running the actor critic model on the maze environment"""
import collections
import statistics
import gymnasium as gym
import tqdm
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import keras
from src.actor_critic import ActorCritic, train_step, episode_trajectory
import src.simple_maze

MIN_EPISODES = 500
MAX_EPISODES = 500
MAX_STEPS = 500

env = gym.make("MorrisMaze-v0", size=20, max_episode_steps=MAX_STEPS)
model = ActorCritic(num_actions=env.action_space.n, num_hidden_units=64)
LEARN_RATE = 0.0001
optimizer = keras.optimizers.Adam(learning_rate=LEARN_RATE)
GAMMA = 0.96


# Keep the last episodes reward
episodes_reward: collections.deque = collections.deque(maxlen=MIN_EPISODES)
losses = []
t = tqdm.trange(MAX_EPISODES)
for i in t:
    initial_state, info = env.reset()

    # since initial_state is a Dict, we need to flatten it
    initial_state_arr = np.concatenate([np.array(initial_state["agent"]),
                                        np.array(initial_state["target"])])
    initial_state_flat = tf.constant(initial_state_arr, dtype=tf.float32)

    # Run a training step
    episode_reward, episode_loss = train_step(
        initial_state_flat, model, optimizer, GAMMA, MAX_STEPS, env)
    episode_reward = int(episode_reward)

    # Keep track of rewards, loss and running average
    episodes_reward.append(episode_reward)
    losses.append(float(episode_loss))
    running_reward = statistics.mean(episodes_reward)
    t.set_postfix(episode_reward=episode_reward, running_reward=running_reward)

    # Show the average episode reward and trajectory
    if i % 50 == 0:
        print(f'Episode {i}: average reward: {running_reward}')

    if i % 100 == 0:
        trajectory, target = episode_trajectory(model, MAX_STEPS, env)
        plt.plot(*zip(*trajectory))
        plt.scatter(target[0], target[1], marker='*', color='red', s=200)
        plt.scatter(trajectory[0][0], trajectory[0][1], marker='*', color='green', s=200)
        plt.title(f"Episode {i} trajectory")
        plt.show()

    if i >= MIN_EPISODES:
        END = i
        break

plt.plot(list(range(MAX_EPISODES)), episodes_reward)
plt.xlabel("Episode")
plt.ylabel("Episode Reward")
plt.title("Episode Reward vs Number of Episodes")
plt.show()

plt.plot(list(range(MAX_EPISODES)), losses)
plt.xlabel("Episode")
plt.ylabel("Loss")
plt.title("Loss vs Number of Episodes")
plt.show()

print(f'\nSolved at episode {END}: average reward: {running_reward:.2f}!')
