"""Simulated network-intrusion / honeypot-deception environment.

Model
-----
The network is a ``rows x cols`` grid of hosts. The attacker enters at
the top-left host (0) and moves through the network toward the
high-value target at the bottom-right host. The defender (the RL agent)
controls ONE decoy (honeypot) and each step moves it at most one host
(stay / up / down / left / right) -- redeploying a decoy takes time, so
the defender must anticipate the attacker's path instead of teleporting.

Attacker behaviour (stochastic, partly goal-directed):
  * with probability ``p_advance`` it moves one step that reduces its
    Manhattan distance to the target (choosing randomly among such
    moves, modelling unknown attacker pathing),
  * otherwise it moves to a random neighbouring host (recon / lateral
    movement noise).

Outcomes:
  * attacker steps onto the decoy  -> caught, reward +10, episode ends
  * attacker reaches the target    -> breach, reward -10, episode ends
  * each step costs -0.1 (encourages fast interception)
  * episode truncates after ``max_steps``

State is a one-hot encoding of (attacker position, decoy position),
size 2 * rows * cols. Action space is Discrete(5): stay, up, down,
left, right (moves that would leave the grid keep the decoy in place). The interface mirrors Gymnasium (reset/step returning obs,
reward, terminated, truncated, info) without depending on it.
"""

import numpy as np


class CyberDeceptionEnv:
    def __init__(self, rows=4, cols=5, max_steps=25, p_advance=0.75,
                 seed=None):
        assert rows >= 2 and cols >= 2
        self.rows, self.cols = rows, cols
        self.n_nodes = rows * cols
        self.target = self.n_nodes - 1
        self.max_steps = max_steps
        self.p_advance = p_advance
        self.rng = np.random.default_rng(seed)
        self.attacker = 0
        self.decoy = self.n_nodes // 2
        self.steps = 0

    @property
    def obs_dim(self):
        return 2 * self.n_nodes

    @property
    def n_actions(self):
        return 5  # stay, up, down, left, right

    def _neighbours(self, node):
        r, c = divmod(node, self.cols)
        out = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols:
                out.append(nr * self.cols + nc)
        return out

    def _distance(self, node):
        r, c = divmod(node, self.cols)
        tr, tc = divmod(self.target, self.cols)
        return abs(tr - r) + abs(tc - c)

    def _obs(self):
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        obs[self.attacker] = 1.0
        obs[self.n_nodes + self.decoy] = 1.0
        return obs

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.attacker = 0
        self.decoy = int(self.rng.integers(0, self.n_nodes))
        self.steps = 0
        return self._obs(), {"attacker": self.attacker, "decoy": self.decoy}

    def step(self, action):
        assert 0 <= action < self.n_actions
        dr, dc = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)][int(action)]
        r, c = divmod(self.decoy, self.cols)
        nr = min(max(r + dr, 0), self.rows - 1)
        nc = min(max(c + dc, 0), self.cols - 1)
        self.decoy = nr * self.cols + nc
        self.steps += 1

        # Attacker moves.
        neighbours = self._neighbours(self.attacker)
        if self.rng.random() < self.p_advance:
            best = min(self._distance(n) for n in neighbours)
            advancing = [n for n in neighbours
                         if self._distance(n) == best]
            self.attacker = int(self.rng.choice(advancing))
        else:
            self.attacker = int(self.rng.choice(neighbours))

        reward, terminated, outcome = -0.1, False, "ongoing"
        if self.attacker == self.decoy:
            reward, terminated, outcome = 10.0, True, "caught"
        elif self.attacker == self.target:
            reward, terminated, outcome = -10.0, True, "breach"
        truncated = self.steps >= self.max_steps and not terminated
        if truncated:
            outcome = "timeout"
        info = {"attacker": self.attacker, "decoy": self.decoy,
                "outcome": outcome, "steps": self.steps}
        return self._obs(), reward, terminated, truncated, info
