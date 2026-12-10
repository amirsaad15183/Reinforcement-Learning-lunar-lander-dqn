
import subprocess
import sys

probe = """
import os
os.environ['KERAS_BACKEND'] = 'tensorflow'
import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
if not gpus:
    raise RuntimeError('TensorFlow cannot see a GPU in this kernel.')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
with tf.device('/GPU:0'):
    x = tf.Variable([[1.0]])
    with tf.GradientTape() as tape:
        y = tf.matmul(x, x)
    grad = tape.gradient(y, x)
if 'GPU:' not in y.device:
    raise RuntimeError('The TensorFlow matrix operation did not use the GPU.')
print('TensorFlow:', tf.__version__, '| Device:', y.device, '| Test gradient:', grad.numpy())
import gymnasium as gym
import imageio_ffmpeg
import subprocess
env = gym.make('LunarLander-v3', render_mode='rgb_array')
env.reset(seed=42)
env.step(0)
print('Frame shape:', env.render().shape)
env.close()
subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-version'], stdout=subprocess.DEVNULL, check=True)
"""
check = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True)
if check.returncode:
    raise RuntimeError(check.stderr or f'GPU/environment check exited with code {check.returncode}')
print(check.stdout.strip())

# %%
# Import the libraries used for training, plotting, and recording.
import os
os.environ['KERAS_BACKEND'] = 'tensorflow'
import tensorflow as tf
from tensorflow import keras

for gpu in tf.config.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(gpu, True)  # Allocate GPU memory as needed.

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import imageio.v2 as imageio
import csv
import random
from collections import deque
from datetime import datetime
from pathlib import Path

# %%
# Set the training parameters for this run.
SEED = 42
ENV_ID = 'LunarLander-v3'
EPISODES = 1200
MAX_STEPS = 1000
GAMMA = 0.99 # future reward
LEARNING_RATE = 0.0005 # weight adjustments
BATCH_SIZE = 64
BUFFER_SIZE = 50000 # agent rememebers last 50K
WARMUP = 1000 #	The agent collects 1,000 steps across as many flights as needed before it starts adjusting its weights.
TRAIN_EVERY = 4 # one training update every four actions
SYNC_EVERY = 1000
EPS_START, EPS_END, EPS_DECAY = 1.0, 0.02, 0.993
HIDDEN = 128
GRAD_CLIP = 10.0
CHECK_EVERY = 50
CHECK_SEEDS = range(10000, 10010)
TEST_SEEDS = range(20000, 20030)


# %%
# Initialize the run and give its outputs a separate folder.
random.seed(SEED)
np.random.seed(SEED)
keras.utils.set_random_seed(SEED)
run_dir = Path('lander_runs') / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
run_dir.mkdir(parents=True)
print('Device:', tf.config.list_physical_devices('GPU'))
print('Output folder:', run_dir.resolve())

# %%
# Inspect the observation and action spaces and test one transition.
env = gym.make(ENV_ID, max_episode_steps=MAX_STEPS)
state, info = env.reset(seed=SEED)
input_size = env.observation_space.shape[0]
n_outputs = env.action_space.n
print('Observation:', state.round(3))
print('State inputs:', input_size, '| Available actions:', n_outputs)
next_state, reward, terminated, truncated, info = env.step(0)
print('One step with engines off:', next_state.round(3), '| Reward:', round(reward, 2))

# %% [markdown]
# ### What the agent observes and earns
# The eight inputs describe horizontal and vertical position, both velocity components, angle, angular velocity, and contact for each leg. The four actions are idle (0), fire the left orientation engine (1), fire the main engine (2), and fire the right orientation engine (3).
# 
# Moving toward the pad, slowing down, and staying upright improve the shaping reward. Each leg contact contributes 10 points to the shaping calculation. Firing a side engine costs 0.03 per frame and the main engine costs 0.3. A safe landing earns a terminal +100 and a crash receives −100. The episode return includes the entire descent, so use the final transition and video to describe the landing. [Gymnasium environment guide](https://gymnasium.farama.org/environments/box2d/lunar_lander/)

# %%
# Build the online DQN and copy its initial weights into the fixed target network.
model = keras.Sequential([
    keras.Input(shape=(input_size,)),
    keras.layers.Dense(HIDDEN, activation='elu'),
    keras.layers.Dense(HIDDEN, activation='elu'),
    keras.layers.Dense(n_outputs)  # One Q-value per action.
])
target = keras.models.clone_model(model)
target.set_weights(model.get_weights())
model.summary()

# %%
# Configure Adam and Huber loss for Q-value regression.
optimizer = keras.optimizers.Adam(learning_rate=LEARNING_RATE, global_clipnorm=GRAD_CLIP)
loss_fn = keras.losses.Huber(delta=1.0)

# %% [markdown]
# ELU follows the course example and lets the network learn nonlinear relationships, such as how the best engine action changes with both tilt and speed. The final linear layer can predict positive or negative returns. Huber loss treats small errors quadratically and large errors linearly, which limits the influence of large early prediction errors.

# %%
# Explore with probability epsilon, otherwise choose the action with the highest Q-value.
def epsilon_greedy_policy(state, epsilon=0.0):
    if epsilon > 0 and random.random() < epsilon:
        return random.randrange(n_outputs)
    q_values = model(state[np.newaxis], training=False)
    return int(tf.argmax(q_values[0]).numpy())

# %%
# Store a bounded history of transitions and sample a random training batch.
replay_buffer = deque(maxlen=BUFFER_SIZE)

def sample_experiences():
    batch = random.sample(replay_buffer, BATCH_SIZE)
    states, actions, rewards, next_states, terminals = zip(*batch)
    return [np.asarray(field)
            for field in (states, actions, rewards, next_states, terminals)]

# %%
# Take one training action and store the transition in replay memory.
def play_one_step(env, state, epsilon):
    action = epsilon_greedy_policy(state, epsilon)
    next_state, reward, terminated, truncated, _ = env.step(action)
    replay_buffer.append((state, action, reward, next_state, terminated))
    return next_state, reward, terminated or truncated

# %%
# Update the online network using one replay batch and fixed next-state Q-values.
@tf.function
def training_step(states, actions, rewards, next_states, terminals):
    next_values = tf.reduce_max(target(next_states, training=False), axis=1)
    ongoing = 1.0 - tf.cast(terminals, tf.float32)
    targets = tf.cast(rewards, tf.float32) + GAMMA * ongoing * next_values

    with tf.GradientTape() as tape:
        all_values = model(states, training=True)
        chosen_values = tf.gather(all_values, actions, axis=1, batch_dims=1)
        loss = loss_fn(targets[:, None], chosen_values[:, None])

    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))

# %% [markdown]
# Both termination and a time limit end the flight loop. Only true termination removes the future-value term in the training target. A timeout can interrupt a state that still has future value.

# %%
# Measure the greedy policy on fixed seeds without updating its weights.
def evaluate(seeds):
    scores = []
    test_env = gym.make(ENV_ID, max_episode_steps=MAX_STEPS)
    try:
        for seed in seeds:
            state, _ = test_env.reset(seed=seed)
            total = 0.0
            while True:
                state, reward, ended, timeout, _ = test_env.step(epsilon_greedy_policy(state))
                total += reward
                if ended or timeout:
                    break
            scores.append(total)
    finally:
        test_env.close()
    return np.array(scores)

# %%
# Train the agent and save the strongest checkpoint according to greedy evaluation reward.
returns, lengths = [], []
best_score = -np.inf
steps = 0
epsilon = EPS_START
with (run_dir / 'training.csv').open('w', newline='') as log:
    writer = csv.writer(log)
    writer.writerow(['episode', 'return', 'length', 'epsilon', 'evaluation_mean'])
    for episode in range(1, EPISODES + 1):
        state, _ = env.reset(seed=SEED + episode)
        total = 0.0
        for length in range(1, MAX_STEPS + 1):
            state, reward, finished = play_one_step(env, state, epsilon)
            total += reward
            steps += 1
            if len(replay_buffer) >= WARMUP and steps % TRAIN_EVERY == 0:
                training_step(*sample_experiences())
            if steps % SYNC_EVERY == 0:
                target.set_weights(model.get_weights())
            if finished:
                break

        returns.append(total)
        lengths.append(length)
        score = None
        if episode == 1 or episode % CHECK_EVERY == 0 or episode == EPISODES:
            score = evaluate(CHECK_SEEDS).mean()
            if score > best_score:
                best_score = score
                model.save_weights(run_dir / 'temp.weights.h5')
                (run_dir / 'temp.weights.h5').replace(run_dir / 'best_dqn.weights.h5')
            print(f'Episode {episode:4d} | Recent mean {np.mean(returns[-50:]):7.1f} | Greedy mean {score:7.1f}')
        writer.writerow([episode, total, length, epsilon, score])
        log.flush()
        epsilon = max(EPS_END, epsilon * EPS_DECAY)
env.close()

# %%
# Plot episode return and length with their 50-episode moving averages.
fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
for ax, values, label in zip(axes, [returns, lengths], ['Episode return', 'Episode length (steps)']):
    ax.plot(range(1, len(values) + 1), values, alpha=0.3, label='One episode')
    window = min(50, len(values))
    average = np.convolve(values, np.ones(window) / window, mode='valid')
    ax.plot(range(window, len(values) + 1), average, label=f'{window}-episode average')
    ax.set_ylabel(label)
    ax.legend()
axes[1].set_xlabel('Training episode')
fig.tight_layout()
fig.savefig(run_dir / 'training_curves.png', dpi=150)
plt.show()
plt.close(fig)

# %%
# Reload the best weights and evaluate the greedy agent on 30 new starting seeds.
model.load_weights(run_dir / 'best_dqn.weights.h5')
scores = evaluate(TEST_SEEDS)
print(f'First 50 training mean: {np.mean(returns[:50]):.1f} | Last 50: {np.mean(returns[-50:]):.1f}')
print(f'Final greedy mean: {scores.mean():.1f} | Standard deviation: {scores.std():.1f}')
print(f'Episodes scoring at least 200: {(scores >= 200).sum()}/{len(scores)}')

# %%
# Record one complete greedy flight and stream each rendered frame directly to the MP4.
video_env = gym.make(ENV_ID, render_mode='rgb_array', max_episode_steps=MAX_STEPS)
video_path = run_dir / 'lander_landing.mp4'
total = 0.0
try:
    state, _ = video_env.reset(seed=30000)
    with imageio.get_writer(video_path, fps=video_env.metadata['render_fps'],
                            codec='libx264', macro_block_size=2) as video:
        video.append_data(video_env.render())
        while True:
            state, reward, ended, timeout, _ = video_env.step(epsilon_greedy_policy(state))
            total += reward
            video.append_data(video_env.render())
            if ended or timeout:
                break
finally:
    video_env.close()
if ended and reward == 100:
    outcome = 'Safe landing'
elif ended and reward == -100:
    outcome = 'Crash or out of bounds'
else:
    outcome = 'Time limit or other ending'
print(f'{outcome} | Episode return: {total:.1f}')
print(video_path.resolve())

# %% [markdown]
# 
# 


