"""Visualization functions for training results, policies, and comparisons.

All plots are saved to files (no interactive display) for inclusion
in the IEEE paper and log files.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


# Color map for actions
ACTION_COLORS = {
    0: '#2ecc71',  # Stand  - green
    1: '#e74c3c',  # Hit    - red
    2: '#3498db',  # Double - blue
    3: '#f39c12',  # Split  - orange
    4: '#9b59b6',  # Surrender - purple
    -1: '#bdc3c7', # Unknown - gray
}
ACTION_LABELS = {0: 'S', 1: 'H', 2: 'D', 3: 'P', 4: 'R', -1: '?'}


def plot_learning_curves(results_by_agent: dict, scenario: str,
                         save_path: str) -> None:
    """Plot average reward vs episodes for multiple agents on the same axes.

    Args:
        results_by_agent: {agent_name: {"eval_results": [(ep, reward, win_rate), ...]}}
        scenario: Scenario name for the title.
        save_path: File path to save the figure.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for agent_name, data in results_by_agent.items():
        evals = data["eval_results"]
        episodes = [e[0] for e in evals]
        rewards = [e[1] for e in evals]
        win_rates = [e[2] for e in evals]

        ax1.plot(episodes, rewards, label=agent_name, linewidth=1.5)
        ax2.plot(episodes, win_rates, label=agent_name, linewidth=1.5)

    ax1.set_xlabel('Episodes')
    ax1.set_ylabel('Average Reward per Hand')
    ax1.set_title(f'Learning Curve — {scenario}')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0, color='black', linestyle='--', alpha=0.3)

    ax2.set_xlabel('Episodes')
    ax2.set_ylabel('Win Rate')
    ax2.set_title(f'Win Rate — {scenario}')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_policy_table(table: np.ndarray, row_labels: list,
                      col_labels: list, title: str,
                      save_path: str) -> None:
    """Plot a policy table as a color-coded heatmap.

    Args:
        table: 2D array of action indices.
        row_labels: Labels for rows (e.g., player sums).
        col_labels: Labels for columns (e.g., dealer upcards).
        title: Plot title.
        save_path: File path to save the figure.
    """
    fig, ax = plt.subplots(figsize=(10, max(6, len(row_labels) * 0.4)))

    # Create color image
    unique_actions = sorted(set(table.flatten()))
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            action = table[i, j]
            color = ACTION_COLORS.get(action, '#bdc3c7')
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=color,
                                        edgecolor='white', linewidth=1))
            ax.text(j + 0.5, i + 0.5, ACTION_LABELS.get(action, '?'),
                    ha='center', va='center', fontsize=10, fontweight='bold',
                    color='white')

    ax.set_xlim(0, table.shape[1])
    ax.set_ylim(0, table.shape[0])
    ax.set_xticks(np.arange(table.shape[1]) + 0.5)
    ax.set_xticklabels(col_labels)
    ax.set_yticks(np.arange(table.shape[0]) + 0.5)
    ax.set_yticklabels(row_labels)
    ax.invert_yaxis()
    ax.set_xlabel('Dealer Upcard')
    ax.set_ylabel('Player Hand')
    ax.set_title(title)

    # Legend
    legend_elements = [plt.Rectangle((0, 0), 1, 1, facecolor=ACTION_COLORS[a],
                                      label=f"{ACTION_LABELS[a]} = {name}")
                       for a, name in [(0, 'Stand'), (1, 'Hit'), (2, 'Double'),
                                       (3, 'Split'), (4, 'Surrender')]
                       if a in unique_actions]
    if legend_elements:
        ax.legend(handles=legend_elements, loc='upper right',
                  bbox_to_anchor=(1.15, 1))

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_all_policies(policy_tables: dict, agent_name: str,
                      scenario: str, save_dir: str) -> None:
    """Plot hard and soft policy tables for an agent.

    Args:
        policy_tables: {"hard": np.array, "soft": np.array}
        agent_name: Name of the agent.
        scenario: Scenario name.
        save_dir: Directory to save figures.
    """
    dealer_labels = ['2', '3', '4', '5', '6', '7', '8', '9', '10', 'A']

    # Hard totals
    hard_labels = [str(s) for s in range(5, 22)]
    plot_policy_table(
        policy_tables["hard"], hard_labels, dealer_labels,
        f"Hard Totals — {agent_name} ({scenario})",
        os.path.join(save_dir, f"{scenario}_{agent_name}_hard.png"),
    )

    # Soft totals
    soft_labels = [str(s) for s in range(13, 22)]
    plot_policy_table(
        policy_tables["soft"], soft_labels, dealer_labels,
        f"Soft Totals — {agent_name} ({scenario})",
        os.path.join(save_dir, f"{scenario}_{agent_name}_soft.png"),
    )


def plot_rule_variation_comparison(results: dict, save_path: str) -> None:
    """Grouped bar chart comparing expected profit across rule variations.

    Args:
        results: {scenario_name: {agent_name: {"eval_results": [...]}}}
        save_path: File path to save the figure.
    """
    scenarios = list(results.keys())
    agents = list(next(iter(results.values())).keys())

    x = np.arange(len(scenarios))
    width = 0.8 / len(agents)

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, agent_name in enumerate(agents):
        values = []
        for scenario in scenarios:
            if agent_name in results[scenario]:
                # Last eval result
                evals = results[scenario][agent_name]["eval_results"]
                values.append(evals[-1][1] if evals else 0)
            else:
                values.append(0)
        ax.bar(x + i * width - 0.4 + width / 2, values, width,
               label=agent_name, alpha=0.8)

    ax.set_xlabel('Scenario')
    ax.set_ylabel('Average Reward per Hand')
    ax.set_title('Expected Profit — Scenario Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=30, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_profit_curve(rewards: list, title: str, save_path: str) -> None:
    """Plot cumulative profit over evaluation episodes.

    Args:
        rewards: List of per-episode rewards.
        title: Plot title.
        save_path: File path to save the figure.
    """
    cumulative = np.cumsum(rewards)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(cumulative, linewidth=0.8, alpha=0.8)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Cumulative Profit')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
