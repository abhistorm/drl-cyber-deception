"""Deep Q-Network implemented in pure NumPy.

A 2-layer MLP Q-network (obs -> 64 ReLU -> actions) with experience
replay, a periodically-synced target network, epsilon-greedy exploration
and Adam optimisation. No deep-learning framework required, so the
project runs anywhere NumPy runs.
"""

from collections import deque

import numpy as np


class _MLP:
    def __init__(self, in_dim, hidden, out_dim, rng):
        self.W1 = rng.normal(0, np.sqrt(2 / in_dim), (in_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, np.sqrt(2 / hidden), (hidden, out_dim))
        self.b2 = np.zeros(out_dim)

    def forward(self, x):
        h = np.maximum(0, x @ self.W1 + self.b1)
        return h @ self.W2 + self.b2, h

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def copy_from(self, other):
        for dst, src in zip(self.params(), other.params()):
            dst[...] = src


class DQNAgent:
    def __init__(self, obs_dim, n_actions, hidden=64, lr=1e-3, gamma=0.95,
                 buffer_size=10000, batch_size=64, target_sync=200,
                 seed=0):
        self.rng = np.random.default_rng(seed)
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_sync = target_sync
        self.online = _MLP(obs_dim, hidden, n_actions, self.rng)
        self.target = _MLP(obs_dim, hidden, n_actions, self.rng)
        self.target.copy_from(self.online)
        self.buffer = deque(maxlen=buffer_size)
        self._adam_m = [np.zeros_like(p) for p in self.online.params()]
        self._adam_v = [np.zeros_like(p) for p in self.online.params()]
        self._adam_t = 0
        self.lr = lr
        self.learn_steps = 0

    def act(self, obs, epsilon=0.0):
        if self.rng.random() < epsilon:
            return int(self.rng.integers(0, self.n_actions))
        q, _ = self.online.forward(obs[None, :])
        return int(np.argmax(q[0]))

    def remember(self, obs, action, reward, next_obs, done):
        self.buffer.append((obs, action, reward, next_obs, done))

    def learn(self):
        if len(self.buffer) < self.batch_size:
            return None
        idx = self.rng.integers(0, len(self.buffer), self.batch_size)
        batch = [self.buffer[i] for i in idx]
        obs = np.stack([b[0] for b in batch])
        actions = np.array([b[1] for b in batch])
        rewards = np.array([b[2] for b in batch], dtype=np.float64)
        next_obs = np.stack([b[3] for b in batch])
        dones = np.array([b[4] for b in batch], dtype=np.float64)

        q_next, _ = self.target.forward(next_obs)
        targets = rewards + self.gamma * (1 - dones) * q_next.max(axis=1)

        q, h = self.online.forward(obs)
        rows = np.arange(self.batch_size)
        errors = q[rows, actions] - targets
        loss = float(np.mean(errors ** 2))

        # Backprop (MSE on the taken actions only).
        dq = np.zeros_like(q)
        dq[rows, actions] = 2 * errors / self.batch_size
        dW2 = h.T @ dq
        db2 = dq.sum(axis=0)
        dh = (dq @ self.online.W2.T) * (h > 0)
        dW1 = obs.T @ dh
        db1 = dh.sum(axis=0)
        grads = [dW1, db1, dW2, db2]

        self._adam_t += 1
        for i, (p, g) in enumerate(zip(self.online.params(), grads)):
            self._adam_m[i] = 0.9 * self._adam_m[i] + 0.1 * g
            self._adam_v[i] = 0.999 * self._adam_v[i] + 0.001 * g ** 2
            m_hat = self._adam_m[i] / (1 - 0.9 ** self._adam_t)
            v_hat = self._adam_v[i] / (1 - 0.999 ** self._adam_t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        self.learn_steps += 1
        if self.learn_steps % self.target_sync == 0:
            self.target.copy_from(self.online)
        return loss
