"""
BlackJack RL Player — Main Entry Point

Trains and evaluates RL agents (Monte Carlo, Q-Learning, SARSA) on
Blackjack under various scenarios: basic strategy, card counting,
and rule variations.

Usage:
    python main.py                       # Run all scenarios (full training)
    python main.py --scenario basic      # Run a single scenario
    python main.py --quick               # Quick run (500K episodes)
    python main.py --eval-only           # Evaluate saved models only

All results are saved to logs/ and results/ directories.
"""

import argparse
import os
import sys
from datetime import datetime

import numpy as np

from config import (
    RuleConfig, TrainingConfig, CountingConfig,
    SCENARIOS, ACTION_NAMES,
)
from environment.blackjack_env import BlackjackEnv
from agents.monte_carlo_agent import MonteCarloAgent
from agents.q_learning_agent import QLearningAgent
from agents.sarsa_agent import SARSAAgent
from counting.thorp_count import ThorpPointCount
from counting.advanced_count import AdvancedCount
from training.trainer import Trainer
from evaluation.evaluator import (
    extract_policy_tables, compare_to_basic_strategy, format_policy_table,
)
from visualization.plots import (
    plot_learning_curves, plot_all_policies, plot_rule_variation_comparison,
)


AGENT_CLASSES = {
    'MonteCarloAgent': MonteCarloAgent,
    'QLearningAgent': QLearningAgent,
    'SARSAAgent': SARSAAgent,
}


def run_scenario(scenario_name: str, rule_config: RuleConfig,
                 training_config: TrainingConfig,
                 run_dir: str,
                 count_system=None,
                 counting_config: CountingConfig = None,
                 seed: int = 42) -> dict:
    """Train all agents on one scenario, evaluate, and generate plots.

    Args:
        run_dir: Root output directory for this run (e.g., runs/2026-03-20_10-30-00).

    Returns:
        Dict mapping agent_name -> {"eval_results": [...], "policy": {...}}
    """
    print(f"\n{'='*60}")
    print(f"Scenario: {scenario_name} | Rules: {rule_config}")
    print(f"Episodes: {training_config.num_episodes:,}")
    if counting_config and counting_config.use_counting:
        print(f"Counting: {count_system.__class__.__name__}")
    print(f"{'='*60}")

    results = {}
    log_dir = os.path.join(run_dir, "logs", scenario_name)
    fig_dir = os.path.join(run_dir, "figures")
    model_dir = os.path.join(run_dir, "models")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    for agent_name, AgentClass in AGENT_CLASSES.items():
        print(f"\n--- Training {agent_name} ---")

        rng = np.random.default_rng(seed)
        env = BlackjackEnv(rule_config, rng=rng)
        agent = AgentClass(training_config, rng=rng)

        # Create a fresh count system instance for each agent
        cs = None
        if count_system is not None:
            cs = count_system.__class__()
            if hasattr(cs, 'total_aces'):
                cs.reset(rule_config.num_decks)

        trainer = Trainer(agent, env, cs, counting_config)
        metrics = trainer.train(
            num_episodes=training_config.num_episodes,
            eval_interval=training_config.eval_interval,
            eval_episodes=training_config.eval_episodes,
            log_dir=log_dir,
        )

        # Extract and save policy
        policy_tables = extract_policy_tables(agent)

        # Compare to basic strategy (only meaningful for basic scenarios)
        comparison = compare_to_basic_strategy(agent)
        print(f"  Basic strategy agreement: {comparison['total_agreement']:.1%}")
        if comparison['hard_differences'][:5]:
            print(f"  Hard diffs (first 5): {comparison['hard_differences'][:5]}")

        # Save policy table to log
        _log_policy(log_dir, agent_name, policy_tables, comparison)

        # Plot policies
        plot_all_policies(policy_tables, agent_name, scenario_name, fig_dir)

        # Save model
        agent.save(os.path.join(model_dir, f"{scenario_name}_{agent_name}.pkl"))

        results[agent_name] = {
            "eval_results": metrics["eval_results"],
            "policy": policy_tables,
            "comparison": comparison,
        }

    # Comparative learning curves
    plot_learning_curves(
        results, scenario_name,
        os.path.join(fig_dir, f"{scenario_name}_learning_curves.png"),
    )

    return results


def _log_policy(log_dir: str, agent_name: str, policy_tables: dict,
                comparison: dict) -> None:
    """Append policy tables and comparison to the log file."""
    log_file = os.path.join(log_dir, f"{agent_name}.log")
    dealer_labels = ['2', '3', '4', '5', '6', '7', '8', '9', '10', 'A']

    with open(log_file, 'a') as f:
        f.write("\n\n=== LEARNED POLICY ===\n")
        f.write("\nHard Totals:\n")
        f.write(format_policy_table(
            policy_tables["hard"],
            [str(s) for s in range(5, 22)],
            dealer_labels,
        ))
        f.write("\n\nSoft Totals:\n")
        f.write(format_policy_table(
            policy_tables["soft"],
            [str(s) for s in range(13, 22)],
            dealer_labels,
        ))
        f.write(f"\n\nBasic Strategy Agreement: {comparison['total_agreement']:.1%}")
        f.write(f"\n  Hard: {comparison['hard_agreement']:.1%}")
        f.write(f"\n  Soft: {comparison['soft_agreement']:.1%}")
        if comparison['hard_differences']:
            f.write("\n\nHard Differences:\n")
            for psum, dv, learned, ref in comparison['hard_differences']:
                f.write(f"  Player {psum} vs Dealer {dv}: {learned} (learned) vs {ref} (reference)\n")
        if comparison['soft_differences']:
            f.write("\nSoft Differences:\n")
            for psum, dv, learned, ref in comparison['soft_differences']:
                f.write(f"  Player {psum} vs Dealer {dv}: {learned} (learned) vs {ref} (reference)\n")


def main():
    parser = argparse.ArgumentParser(
        description="Train RL agents to play Blackjack"
    )
    parser.add_argument('--scenario', type=str, default=None,
                        help='Run a specific scenario (basic, dealer_hits_soft17, '
                             'surrender, double_after_split, thorp_count, advanced)')
    parser.add_argument('--quick', action='store_true',
                        help='Quick run with 500K episodes')
    parser.add_argument('--eval-only', action='store_true',
                        help='Evaluate saved models only')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    args = parser.parse_args()

    # Training config
    if args.quick:
        tc = TrainingConfig(
            num_episodes=500_000,
            eval_interval=50_000,
            eval_episodes=50_000,
            epsilon_decay_episodes=300_000,
        )
        print("Quick mode: 500K episodes per scenario")
    else:
        tc = TrainingConfig()
        print(f"Full mode: {tc.num_episodes:,} episodes per scenario")

    # Create unique run directory with timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.join("runs", timestamp)
    os.makedirs(run_dir, exist_ok=True)
    print(f"Run directory: {run_dir}")

    # Counting config
    cc = CountingConfig(use_counting=True)

    all_results = {}

    # Define the full scenario matrix
    scenario_defs = [
        # (name, rule_config, count_system, counting_config, training_override)
        ("basic", RuleConfig(), None, None, None),
        ("dealer_hits_soft17", SCENARIOS["dealer_hits_soft17"], None, None, None),
        ("surrender", SCENARIOS["surrender"], None, None, None),
        ("double_after_split", SCENARIOS["double_after_split"], None, None, None),
        ("thorp_count", RuleConfig(), ThorpPointCount(), cc, None),
        ("thorp_dealer_hits_soft17", SCENARIOS["dealer_hits_soft17"],
         ThorpPointCount(), cc, None),
        ("thorp_surrender", SCENARIOS["surrender"], ThorpPointCount(), cc, None),
        ("advanced", RuleConfig(), AdvancedCount(), cc, None),
    ]

    for name, rules, cs, cc_local, tc_override in scenario_defs:
        if args.scenario and args.scenario != name:
            continue
        train_cfg = tc_override or tc
        all_results[name] = run_scenario(
            name, rules, train_cfg, run_dir, cs, cc_local, args.seed,
        )

    # Summary comparison plot
    if len(all_results) > 1:
        plot_rule_variation_comparison(
            all_results,
            os.path.join(run_dir, "figures", "scenario_comparison.png"),
        )

    # Print summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"{'Scenario':<25} {'Agent':<20} {'Avg Reward':>12} {'Win Rate':>10}")
    print("-" * 67)
    for scenario_name, agent_results in all_results.items():
        for agent_name, data in agent_results.items():
            evals = data["eval_results"]
            if evals:
                last_reward = evals[-1][1]
                last_win = evals[-1][2]
                print(f"{scenario_name:<25} {agent_name:<20} "
                      f"{last_reward:>+12.4f} {last_win:>10.3f}")

    print(f"\nAll output saved to: {run_dir}/")


if __name__ == "__main__":
    main()
