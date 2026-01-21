import gymnasium as gym
import torch
import time
from agent import Agent
from utils import record_episode

def evaluate():
    env = gym.make("LunarLander-v3", render_mode="rgb_array")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = Agent(
        state_dim=state_dim,
        action_dim=action_dim,
        epsilon=0.0,         
        epsilon_min=0.0,
        epsilon_decay=1.0,
    )

    agent.q_network.load_state_dict(
        torch.load("models/dqn_lunarlander.pt", map_location=agent.device)
    )
    agent.q_network.eval()

    episodes = 5

    for ep in range(episodes):
        state, _ = env.reset()
        done = False
        total_reward = 0

        while not done:
            action = agent.select_action(state)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
            time.sleep(0.02)  

        print(f"Episode {ep} | Reward: {total_reward:.2f}")
        
    record_episode(env, agent, path="lunarlander.gif")
    env.close()


if __name__ == "__main__":
    evaluate()
