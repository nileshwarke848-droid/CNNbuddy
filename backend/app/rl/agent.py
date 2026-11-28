"""Tiny DQN — CNN policy on game pixels. Optimized for CPU throughput."""
import random
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

ACTIONS = 3  # left, stay, right
CAPACITY = 20000


class DQN(nn.Module):
    def __init__(self, in_channels: int = 1, num_actions: int = ACTIONS, size: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 8, 3, stride=2), nn.ReLU(),   # 32 -> 15
            nn.Conv2d(8, 16, 3, stride=2), nn.ReLU(),            # 15 -> 7
        )
        flat = 16 * 7 * 7                                       # 784
        self.head = nn.Sequential(
            nn.Linear(flat, 64), nn.ReLU(),
            nn.Linear(64, num_actions),
        )

    def forward(self, x):
        return self.head(self.conv(x).reshape(x.size(0), -1))


class ReplayBuffer:
    """Preallocated circular buffer — uint8 frames, no per-step copies."""

    def __init__(self, capacity: int = CAPACITY, size: int = 32):
        self.capacity = capacity
        self.size = size
        self.s = np.zeros((capacity, size, size), dtype=np.uint8)
        self.s2 = np.zeros((capacity, size, size), dtype=np.uint8)
        self.a = np.zeros(capacity, dtype=np.int64)
        self.r = np.zeros(capacity, dtype=np.float32)
        self.d = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.count = 0

    def push(self, s, a, r, s2, d):
        i = self.pos
        self.s[i] = (s * 255).astype(np.uint8) if s.max() <= 1.0 else s.astype(np.uint8)
        self.s2[i] = (s2 * 255).astype(np.uint8) if s2.max() <= 1.0 else s2.astype(np.uint8)
        self.a[i] = a
        self.r[i] = r
        self.d[i] = float(d)
        self.pos = (self.pos + 1) % self.capacity
        self.count = min(self.count + 1, self.capacity)

    def sample(self, batch: int):
        idx = np.random.randint(0, self.count, size=batch)
        s = torch.from_numpy(self.s[idx]).float().div_(255.0).unsqueeze(1)
        s2 = torch.from_numpy(self.s2[idx]).float().div_(255.0).unsqueeze(1)
        a = torch.from_numpy(self.a[idx])
        r = torch.from_numpy(self.r[idx])
        d = torch.from_numpy(self.d[idx])
        return s, a, r, s2, d

    def __len__(self):
        return self.count


class Agent:
    def __init__(self, lr: float = 1e-3):
        self.online = DQN()
        self.target = DQN()
        self.target.load_state_dict(self.online.state_dict())
        self.opt = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.buffer = ReplayBuffer()
        self.gamma = 0.99
        self.steps_since_sync = 0
        self.sync_every = 250
        self.tick = 0

    def act(self, frame: np.ndarray, epsilon: float) -> int:
        if random.random() < epsilon:
            return random.randrange(ACTIONS)
        with torch.no_grad():
            x = torch.from_numpy(frame).float().unsqueeze(0).unsqueeze(0)
            return int(self.online(x).argmax(1).item())

    def learn(self, batch_size: int = 64) -> Optional[float]:
        self.tick += 1
        if self.tick % 2:  # learn every 2nd step
            return None
        if len(self.buffer) < 500:
            return None
        s, a, r, s2, d = self.buffer.sample(batch_size)
        with torch.no_grad():
            next_q = self.target(s2).max(1).values
            target = r + self.gamma * next_q * (1 - d)
        q = self.online(s).gather(1, a.unsqueeze(1)).squeeze(1)
        loss = nn.functional.smooth_l1_loss(q, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.opt.step()
        self.steps_since_sync += 1
        if self.steps_since_sync >= self.sync_every:
            self.target.load_state_dict(self.online.state_dict())
            self.steps_since_sync = 0
        return float(loss.item())

    def state_dict(self):
        return self.online.state_dict()

    def load_state_dict(self, sd):
        self.online.load_state_dict(sd)
        self.target.load_state_dict(sd)
