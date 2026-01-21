import random
from collections import deque
from typing import Deque, Tuple
import numpy as np


class ReplayBuffer:

    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        state,
        action,
        reward,
        next_state,
        done,
    ):
        #Store one transition in the buffer.
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        #Randomly sample a batch of transitions.
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones),
        )

    def __len__(self):
        return len(self.buffer)




# test buffer
def test_buffer():
    buffer = ReplayBuffer(capacity=5)

    for i in range(5):
        buffer.push(
            state=np.array([i]),
            action=i,
            reward=float(i),
            next_state=np.array([i + 1]),
            done=False,
        )

    print("Buffer size:", len(buffer))

    states, actions, rewards, next_states, dones = buffer.sample(3)

    print("States:", states)
    print("Actions:", actions)
    print("Rewards:", rewards)
