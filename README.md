# LunarLander DQN

This project implements a **Deep Q-Network (DQN)** agent that learns to solve the **LunarLander-v3** environment from Gymnasium using reinforcement learning.

The goal of the agent is to land the spacecraft safely by controlling its thrusters based on continuous state observations.

---

## Environment

- **Environment:** LunarLander-v3 (Gymnasium)
- **State space:** 8-dimensional continuous vector  
  (position, velocity, angle, angular velocity, leg contact)
- **Action space:** 4 discrete actions  
  (do nothing, fire left engine, fire main engine, fire right engine)

---

## ⚙️ Method

The agent is trained using **Deep Q-Learning (DQN)** with the following components:

- Q-network: small fully connected neural network (MLP)
- Replay Buffer for experience replay
- Target Network to stabilize learning
- Epsilon-greedy exploration strategy
- Mean Squared Error (MSE) loss
- Adam optimizer

The neural network estimates **Q(s, a)** — the expected cumulative future reward of taking action *a* in state *s*.

---

## Training Progress

The plot below shows episode rewards during training.  
After a few hundred episodes, the agent learns a stable landing policy.

![Training rewards](rewards.png)

---

## Trained Agent in Action

Below is a rollout of the trained agent successfully landing the spacecraft:

![Trained agent](lunarlander.gif)

---

## How to Run

### Train the agent
```bash
uv run python -m src.train
