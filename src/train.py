import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from agent import Agent
from replay_buffer import ReplayBuffer
import os
from utils import plot_rewards

os.makedirs("models", exist_ok=True)

def train():
    env = gym.make("LunarLander-v3")

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = Agent(
        state_dim=state_dim,
        action_dim=action_dim,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
    )

    target_network = Agent(
        state_dim=state_dim,
        action_dim=action_dim,
        epsilon=0.0,
        epsilon_min=0.0,
        epsilon_decay=1.0,
    ).q_network

    target_network.load_state_dict(agent.q_network.state_dict())
    target_network.eval()

    optimizer = Adam(agent.q_network.parameters(), lr=1e-3)

    buffer = ReplayBuffer(capacity=50_000)

    batch_size = 64
    gamma = 0.99
    target_update_freq = 1000

    total_steps = 0
    episodes = 600
    episode_rewards = []

    for episode in range(episodes):
        state, _ = env.reset()
        episode_reward = 0
        done = False

        while not done:
            total_steps += 1

            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            buffer.push(state, action, reward, next_state, done)
            state = next_state
            episode_reward += reward

            if len(buffer) >= batch_size:
                (
                    states,
                    actions,
                    rewards,
                    next_states,
                    dones,
                ) = buffer.sample(batch_size)

                states = torch.tensor(states, dtype=torch.float32)
                actions = torch.tensor(actions, dtype=torch.int64)
                rewards = torch.tensor(rewards, dtype=torch.float32)
                next_states = torch.tensor(next_states, dtype=torch.float32)
                dones = torch.tensor(dones, dtype=torch.float32)

                q_values = agent.q_network(states)
                q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

                with torch.no_grad():
                    next_q_values = target_network(next_states)
                    max_next_q = next_q_values.max(1)[0]
                    target_q = rewards + gamma * max_next_q * (1 - dones)

                loss = F.mse_loss(q_values, target_q)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if total_steps % target_update_freq == 0:
                target_network.load_state_dict(agent.q_network.state_dict())

        episode_rewards.append(episode_reward)
        agent.decay_epsilon()

        print(
            f"Episode {episode:4d} | "
            f"Reward: {episode_reward:7.2f} | "
            f"Epsilon: {agent.epsilon:.3f}"
        )
        
    np.save("rewards.npy", episode_rewards)
    plot_rewards(episode_rewards, save_path="rewards.png")
    torch.save(agent.q_network.state_dict(), "models/dqn_lunarlander.pt")


    env.close()


if __name__ == "__main__":
    train()
