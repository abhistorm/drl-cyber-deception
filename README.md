# DRL Cyber Deception

A Deep Q-Network (DQN) defender that learns where to move a honeypot
decoy to intercept an attacker moving through a simulated network —
implemented in pure NumPy, no deep-learning framework required.

![Environment](docs/images/environment.png)

*Figure 1 — The simulated network: a 4×5 grid of hosts. The attacker
enters at node 0 and moves toward the target server (node 19); the
defender moves one decoy host-by-host to intercept it.*

## Problem

Honeypots and decoys only work if the attacker actually touches them.
In a network with many hosts and an attacker whose exact path is
unknown, decoy placement is a sequential decision problem under
uncertainty — a natural fit for reinforcement learning. This project
builds a small, fully reproducible simulation of that problem and
trains a DQN agent to solve it. It is a research-style prototype
inspired by my deep-RL work on cyber deception at IIT Mandi; it is a
simulation, not a production security tool.

## Environment

- **Network:** 4×5 host grid; attacker enters at node 0, target is
  node 19 (bottom-right).
- **Attacker:** each step, with probability 0.75 it moves one host
  closer to the target (random tie-breaking among shortest-path moves,
  modelling unknown attacker pathing); otherwise it moves to a random
  neighbouring host (recon/lateral-movement noise).
- **Defender (agent):** controls one decoy; each step it can stay or
  move the decoy one host (up/down/left/right). The decoy cannot
  teleport — the agent must anticipate the attacker's path.
- **Reward:** +10 if the attacker steps onto the decoy (caught),
  −10 if it reaches the target (breach), −0.1 per step.
- **State:** one-hot encoding of (attacker position, decoy position),
  40 dimensions. **Actions:** 5. Episodes truncate at 25 steps.
- Gymnasium-style `reset`/`step` interface, implemented from scratch.

## Agent

DQN in pure NumPy: 40 → 64 (ReLU) → 5 MLP Q-network, experience replay
(10k buffer, batch 64), target network synced every 200 learn steps,
epsilon-greedy exploration (1.0 → 0.05), Adam optimiser, γ = 0.95.

## Results (measured, seed 42)

Training: 6,000 episodes (`python train.py`, ~30 s on CPU).

| Metric | Value |
|---|---|
| Mean episode reward, first 100 episodes | −4.50 |
| Mean episode reward, last 100 episodes | +9.31 |
| Trained policy, 500 held-out episodes: mean reward | **+9.76** |
| Trained policy: catch rate / breach rate | **100% / 0%** |
| Random decoy movement: mean reward | −4.51 |
| Random baseline: catch rate / breach rate | 30.8% / 69.2% |

![Reward curve](docs/images/reward_curve.png)

*Figure 2 — Learning curve over 6,000 training episodes: per-episode
reward (light) and 50-episode moving average (dark). The agent goes
from mostly breaches to reliably intercepting the attacker.*

![Policy comparison](docs/images/policy_comparison.png)

*Figure 3 — Trained DQN vs random decoy movement on 500 evaluation
episodes with held-out seeds: catch rate 100% vs 30.8%.*

Honest caveat: this is a small, fully-observed simulation with a
single attacker and known dynamics, so a near-optimal policy exists
and the DQN finds it. Real networks add partial observability,
multiple attackers and decoy-detection behaviour — see Limitations.

Unit tests: **8/8 passing** (`python -m unittest discover -s tests`),
covering env reset/step semantics, catch/breach/truncation outcomes,
seed determinism, and DQN learning on a fixed batch.

## How to run

```bash
git clone https://github.com/abhistorm/drl-cyber-deception.git
cd drl-cyber-deception
pip install -r requirements.txt
python3 train.py                 # trains, writes results/metrics.json
                                 # and results/reward_curve.csv
python3 -m unittest discover -s tests
python3 make_images.py           # regenerate README figures
```

## Architecture

```
deception/
  env.py     CyberDeceptionEnv: grid network, stochastic attacker,
             decoy movement, rewards (Gymnasium-style API)
  dqn.py     DQNAgent: NumPy MLP Q-network, replay buffer, target
             network, Adam, epsilon-greedy
train.py     training loop + evaluation vs random baseline
results/     metrics.json, reward_curve.csv (from the run above)
tests/       unittest suite (8 tests)
```

## Limitations / future work

- Fully observed attacker position; a realistic version needs partial
  observability (alerts/logs only) — a POMDP.
- Single decoy, single attacker, grid topology instead of a real
  network graph with services and vulnerabilities.
- Attacker does not adapt to or fingerprint the decoy; adversarial /
  multi-agent training is the natural next step, along with
  Double/Dueling DQN and larger topologies.

## Tech stack

Python 3, NumPy (agent + environment), matplotlib (figures),
`unittest`.

## License

MIT — see [LICENSE](LICENSE).
