# How I trained a LunarLander agent

Amir Saad · COMP257 · TensorFlow and Gymnasium

I trained a Deep Q-Network (DQN) for 1,200 flights in LunarLander-v3. My goal was to learn when to fire each engine from the rewards the lander received. The recorded flight landed safely, but the agent scored at least 200 on only 17 of 30 new flights. That difference is why I evaluated the policy across multiple starting conditions.

## 1. Connect an action to its consequences

I used `env.reset()` to start a flight and `env.step(0)` to observe what happened with the engines off. Each state has eight values covering position, velocity, angle, angular velocity and two leg contacts. At each step I could do nothing, fire either side engine or fire the main engine.

The main engine costs 0.3 points per frame. Firing it can still be the best choice if slowing down prevents a crash. I used the discounted return $G_t = r_t + 0.99r_{t+1} + 0.99^2r_{t+2} + \cdots$ to express this trade-off. The score I logged for a flight was the simple sum of its rewards.

## 2. Estimate the value of each action

I passed the eight inputs through two 128-unit ELU layers. Their nonlinear activations let the effect of speed depend on tilt. The four linear outputs estimate the expected discounted return for each possible first action. They can be negative, and they do not need to add up to one.

In `epsilon_greedy_policy()`, I chose a random action with probability $\epsilon$ and otherwise selected the largest Q-value. After each episode I set $\epsilon \leftarrow \max(0.02, 0.993\epsilon)$, starting at 1. This gave the agent time to explore before relying heavily on its predictions.

## 3. Learn from earlier flights

`play_one_step()` stored the state, action, reward, next state and termination flag. I kept the latest 50,000 transitions. After collecting 1,000 steps, I called `sample_experiences()` every fourth step to draw 64 transitions at random. Mixing flights reduced the chance that one update would be dominated by consecutive frames of the same descent.

## 4. Calculate and correct a prediction

In `training_step()` I calculated a target for each sampled action using a separate network.

$$
y = r + 0.99(1-d)\max_{a'} Q_{\text{target}}(s',a')
$$

For example, if the reward were −0.3 and the best next-state estimate were 10, the target would be **9.6**. If the online network predicted 7 for the action I took, it would underestimate the target by 2.6. For a safe terminal landing, $d=1$ and the target is simply +100. A 1,000-step timeout stops the loop but leaves $d=0$, since the interrupted state can still have future value.

I used `tf.gather()` to select the prediction for the action taken. Huber loss grows quadratically for errors up to 1 in magnitude and linearly beyond that, limiting the influence of large errors. `GradientTape` calculated the gradients and Adam updated the online weights with a learning rate of 0.0005 and a global gradient norm limit of 10. I copied those weights to the target network every 1,000 environment steps so the target stayed stable between copies.

## 5. Choose a checkpoint and test it

I ran `evaluate()` without exploration or weight updates after episode 1 and every 50 episodes. Using the same ten seeds each time made checkpoint comparisons more consistent. Episode **550** had the highest mean (236.2), slightly ahead of episode 1,200 (233.9). I reloaded the saved weights from episode 550 for the final test.

![Training returns and flight lengths with 50-episode averages](lander_runs/20261209_140451_602062/training_curves.png)

| Measurement | Result |
| --- | ---: |
| First 50 training flights, mean return | −165.7 |
| Last 50 training flights, mean return | 238.5 |
| 30 fresh test seeds, mean return | 183.5 |
| Test standard deviation | 89.7 |
| Test flights scoring at least 200 | 17/30 |

The training average improved by 404.2 points. The test average fell below 200 and varied substantially across seeds. Selecting the best result on ten repeated seeds may have favored a checkpoint that did particularly well on those starts. I would next compare several training runs on a larger validation set and track terminal outcomes separately. A score threshold alone cannot tell me how many flights landed safely.

## 6. Inspect one landing

I recorded [a separate flight](lander_landing.mp4) on seed 30000. Its final reward of +100 confirmed a safe landing. The full flight earned 261.6 points. To watch it without retraining, open the [notebook](Amir_COMP257_Assignment04_TensorFlow.ipynb) in Jupyter and run the last code cell from the project folder.

The [training log](lander_runs/20261209_140451_602062/training.csv) contains the episode and checkpoint scores. The notebook retains the final test summary and recording output.
