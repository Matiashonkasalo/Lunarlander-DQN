import random
import numpy as np
import torch
from dqn import DQN


class Agent:
    def __init__(
        self,
        state_dim,
        action_dim,
        epsilon,
        epsilon_min,
        epsilon_decay,
        device = "cpu",
    ):
        self.action_dim = action_dim

        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.device = device

        self.q_network = DQN(state_dim, action_dim).to(self.device)

    def select_action(self, state):
        # Exploration: random action
        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)

        # Exploitation: best action according to Q-network
        state_tensor = (
            torch.tensor(state, dtype=torch.float32)
            .unsqueeze(0)
            .to(self.device)
        )

        with torch.no_grad():
            q_values = self.q_network(state_tensor)

        action = int(torch.argmax(q_values, dim=1).item())
        return action

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)



def test():

    agent = Agent(
        state_dim=8,
        action_dim=4,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.99,
    )

    dummy_state = np.random.randn(8)

    actions = [agent.select_action(dummy_state) for _ in range(10)]
    print(actions)

test()