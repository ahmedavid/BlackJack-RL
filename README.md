# Reinforcement Learning BlackJack Player

A self-learning Blackjack player using tabular Reinforcement Learning methods, implemented from scratch without external RL frameworks.

## Requirements

- Python 3.9+
- NumPy
- Matplotlib

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Run all scenarios (full training — ~5M episodes each, takes a while)
python main.py

# Quick test run (500K episodes)
python main.py --quick

# Run a specific scenario
python main.py --scenario basic
python main.py --scenario thorp_count
python main.py --scenario surrender

# Set random seed
python main.py --quick --seed 123
```

### Available Scenarios

| Scenario | Description | Task |
|----------|-------------|------|
| `basic` | Standard rules, no counting | P3.1 (1) |
| `dealer_hits_soft17` | Dealer hits on soft 17 | P3.1 (3) |
| `surrender` | Late surrender allowed | P3.1 (3) |
| `double_after_split` | Double down after split allowed | P3.1 (3) |
| `thorp_count` | Hi-Lo card counting with bet sizing | P3.1 (2) |
| `thorp_dealer_hits_soft17` | Counting + dealer hits soft 17 | P3.1 (3) |
| `thorp_surrender` | Counting + surrender | P3.1 (3) |
| `advanced` | Advanced counting (Wong Halves + ace side count) | P3.1 (4) |

## RL Algorithms

Three tabular RL algorithms are trained and compared for each scenario:

1. **Monte Carlo Control** — First-visit MC with epsilon-greedy exploration and incremental mean updates.
2. **Q-Learning** — Off-policy TD(0) control.
3. **SARSA** — On-policy TD(0) control.

## Project Structure

```
BlackJack-RL/
├── main.py                  # Entry point
├── config.py                # Hyperparameters and rule configs
├── environment/             # Blackjack game engine
│   ├── card.py              # Card and Shoe classes
│   ├── hand.py              # Hand value calculation
│   ├── rules.py             # Available actions, dealer logic
│   └── blackjack_env.py     # Full environment (reset/step interface)
├── agents/                  # RL agents
│   ├── base_agent.py        # Q-table, epsilon-greedy base class
│   ├── monte_carlo_agent.py # First-visit MC
│   ├── q_learning_agent.py  # Q-Learning
│   └── sarsa_agent.py       # SARSA
├── counting/                # Card counting systems
│   ├── thorp_count.py       # Hi-Lo point count (Thorp)
│   └── advanced_count.py    # Wong Halves + ace side count
├── training/
│   └── trainer.py           # Training loop orchestration
├── evaluation/
│   └── evaluator.py         # Policy extraction, basic strategy comparison
├── visualization/
│   └── plots.py             # Learning curves, policy heatmaps
├── logs/                    # Training logs (generated)
└── results/                 # Figures and saved models (generated)
```

## Output

After training, the following are generated:

- **`logs/<scenario>/<Agent>.log`** — Training progress with timestamps, final policy tables, and basic strategy agreement.
- **`results/figures/`** — Learning curves, policy heatmaps (hard/soft totals), and scenario comparison charts.
- **`results/models/`** — Saved Q-tables (pickle format) for later evaluation.

## References

1. Richard S. Sutton and Andrew G. Barto. *Reinforcement Learning: An Introduction*. MIT Press, 2nd edition, 2018.
2. Edward O. Thorp. *Beat the Dealer*. Vintage, New York, 1966.
