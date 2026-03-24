# Project Progress — BlackJack RL Player

**Last updated:** 2026-03-24
**Status:** Implementation complete, not yet validated with full training runs

---

## What This Project Is

Academic assignment (Tasks P3.1 + P3.2) to build a self-learning Blackjack player using tabular RL, implemented from scratch (no RL frameworks). Deliverables: commented source code + log files (P3.1), and a 6-page IEEE conference paper (P3.2).

**References:**
- RL theory: Sutton & Barto, *Reinforcement Learning: An Introduction*, 2nd ed., 2018
- Blackjack strategy & counting: Thorp, *Beat the Dealer*, 1966

---

## Decisions Made

### Language & Libraries
- **Python** with NumPy + Matplotlib only. No RL frameworks (per assignment rules).

### RL Algorithms (3 implemented, for comparison in paper)
| Algorithm | Type | Update |
|-----------|------|--------|
| Monte Carlo Control | On-policy | First-visit, end of episode |
| Q-Learning | Off-policy TD | Every step |
| SARSA | On-policy TD | Every step |

All three are trained on every scenario, allowing paper comparison of:
- bias-variance tradeoff (MC vs TD)
- on-policy vs off-policy (SARSA vs Q-Learning)
- convergence speed

### Rule Variations (3 chosen)
1. **Dealer hits soft 17** (H17)
2. **Late surrender** allowed
3. **Double after split** (DAS)

### Counting Systems
- **Thorp Hi-Lo** (Task P3.1.2): +1 for 2-6, 0 for 7-9, -1 for 10-A. True count bins [-5, +15].
- **Advanced / Wong Halves** (Task P3.1.4): fractional values (e.g. 5=+1.5, 9=-0.5) + ace side count → richer state (true_count_bin, ace_richness_bin). Not constrained to human playability.

### Shoe
- Configurable num_decks (default 6). Reshuffles when fewer than 52 cards remain.

### Output directory
Each `main.py` run saves everything under `runs/<timestamp>/` — never overwrites previous runs.
Structure per run:
```
runs/2026-03-24_10-30-00/
├── logs/<scenario>/<AgentName>.log
├── figures/
│   ├── <scenario>_learning_curves.png
│   ├── <scenario>_<agent>_policy.png
│   └── scenario_comparison.png
└── models/<scenario>_<AgentName>.pkl
```

---

## Scenario Matrix

8 scenarios × 3 agents = 24 training runs per full execution.

| Scenario key | Rules | Counting | Task |
|---|---|---|---|
| `basic` | default | none | P3.1.1 |
| `dealer_hits_soft17` | H17 | none | P3.1.3 |
| `surrender` | surrender | none | P3.1.3 |
| `double_after_split` | DAS | none | P3.1.3 |
| `thorp_count` | default | Thorp Hi-Lo | P3.1.2 |
| `thorp_dealer_hits_soft17` | H17 | Thorp Hi-Lo | P3.1.3 |
| `thorp_surrender` | surrender | Thorp Hi-Lo | P3.1.3 |
| `advanced` | default | Wong Halves + ace side count | P3.1.4 |

---

## File Structure

```
BlackJack-RL/
├── main.py                      # Entry point — runs all scenarios, saves to runs/<timestamp>/
├── config.py                    # RuleConfig, TrainingConfig, CountingConfig, SCENARIOS
├── environment/
│   ├── card.py                  # Card, Shoe (NumPy shuffle, tracks cards dealt)
│   ├── hand.py                  # Hand (value, soft/hard, bust, blackjack, can_split)
│   ├── rules.py                 # RuleSet — available actions, dealer_should_hit()
│   └── blackjack_env.py         # BlackjackEnv — reset()/step() interface, split queue
├── agents/
│   ├── base_agent.py            # BaseAgent — Q-table (defaultdict), epsilon-greedy, save/load
│   ├── monte_carlo_agent.py     # First-visit MC, incremental mean update
│   ├── q_learning_agent.py      # Off-policy TD Q-Learning
│   └── sarsa_agent.py           # On-policy TD SARSA
├── counting/
│   ├── thorp_count.py           # Hi-Lo, true count, bet sizing
│   └── advanced_count.py        # Wong Halves + ace side count, ace_richness_bin
├── training/
│   └── trainer.py               # Training loop — handles MC (trajectory) and TD (step)
├── evaluation/
│   └── evaluator.py             # extract_policy_tables(), compare_to_basic_strategy()
├── visualization/
│   └── plots.py                 # Learning curves, policy heatmaps, scenario comparison
├── README.md
├── TASK.md                      # Original assignment
└── PROGRESS.md                  # This file
```

---

## Key Design Details

### State Representation
- **Basic:** `(player_sum, dealer_upcard, usable_ace)` → ~360 states
- **With counting:** `(player_sum, dealer_upcard, usable_ace, true_count_bin)` → ~7,560 states
- **Advanced:** adds `ace_richness_bin` → ~22,680 states
- All states are tabular (dict keys). No function approximation needed.

### Action Space
`0=stand, 1=hit, 2=double, 3=split, 4=surrender`
`RuleSet.get_available_actions()` filters to legal actions given hand state and rule config.

### Reward Structure
- Undiscounted (γ=1.0). Terminal reward only: +1 win, -1 loss, 0 push, +1.5 BJ, -0.5 surrender, ×2 for doubles.
- Q-values directly estimate expected profit per unit bet.

### Split Handling
Splits create a hand queue inside `BlackjackEnv`. Agent sees each sub-hand as a sequential decision. Final reward = sum of all sub-hand payoffs. Max 4 hands (3 splits). Split aces receive exactly one card each.

### Card Counting Integration
Count system observes every dealt card. True count = running_count / decks_remaining. Discretized into integer bins, clamped to configured range. Bet is determined before each hand (outside the action space) based on true count.

### Training Hyperparameters (defaults)
| Parameter | Value |
|---|---|
| Episodes (basic/counting) | 5,000,000 |
| Episodes (advanced) | 8,000,000 |
| Eval interval | 100,000 |
| Eval episodes | 100,000 |
| Epsilon start | 1.0 |
| Epsilon end | 0.01 |
| Epsilon decay over | 3,000,000 episodes |
| Learning rate (TD) | 0.01 |

Quick mode (`--quick`): 500K episodes, faster for smoke testing.

---

## What Still Needs Doing

- [ ] **Validate correctness** — run `--quick` and check that basic strategy agreement is >90% for all 3 agents. Known reference table is hardcoded in `evaluator.py`.
- [ ] **Full training run** — run all 8 scenarios at 5M episodes and collect log files for the paper.
- [ ] **Paper (P3.2)** — 6-page IEEE format. Suggested sections: Abstract, Introduction, Description of RL Player, Experiments & Evaluation, Conclusion, References.
- [ ] **Paper questions to address:**
  - How do MC vs Q-Learning vs SARSA behave for blackjack specifically?
  - State-action space size estimate and Q-value stability?
  - Why did rule changes lead to the observed policy changes?
  - Are learned profit estimates correct (compare to known house edges)?

---

## Known Considerations / Watch-outs

- Rare states (e.g., player sum 4 at true count +15) will have noisy Q-values even at 5M episodes — worth discussing in paper as a limitation of tabular methods.
- MC convergence is naturally slower than TD here because blackjack hands typically involve few decision steps (low variance in episode length), but MC still works fine.
- SARSA is more conservative than Q-Learning because it learns about the epsilon-greedy policy, not the greedy policy — expect slight differences in surrender/double thresholds.
- The `--eval-only` flag in the README/docstring is not yet implemented in `main.py` (argument defined but no model-loading path written).
