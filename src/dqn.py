import torch
import torch.nn as nn


class DQN(nn.Module):

    def __init__(self, state_dim, action_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, state: torch.Tensor):
        return self.net(state)




state_dim = 8      
action_dim = 4  
model = DQN(state_dim, action_dim)

dummy_state = torch.randn(1, state_dim)
q_values = model(dummy_state)

print(q_values)
print(q_values.shape)
