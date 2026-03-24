"""Advanced card counting system — not constrained to human playability.

Uses a finer-grained point system inspired by Wong Halves:
    2: +0.5, 3: +1, 4: +1, 5: +1.5, 6: +1, 7: +0.5
    8: 0, 9: -0.5, 10/J/Q/K: -1, A: -1

Additionally tracks ace side count (aces remaining vs expected)
to provide a richer state representation for the RL agent.

State extension: (true_count_bin, ace_richness_bin)
    ace_richness: 0=poor, 1=normal, 2=rich
"""

from environment.card import Card


class AdvancedCount:
    """Enhanced counting with fractional values and ace side count."""

    COUNT_VALUES = {
        1: -1.0,   # Ace
        2: +0.5,
        3: +1.0,
        4: +1.0,
        5: +1.5,
        6: +1.0,
        7: +0.5,
        8: 0.0,
        9: -0.5,
        10: -1.0,
    }

    def __init__(self):
        self.running_count = 0.0
        self.aces_seen = 0
        self.total_aces = 0
        self.cards_seen = 0
        self.total_cards = 0

    def observe_card(self, card: Card) -> None:
        """Update counts after seeing a card."""
        self.running_count += self.COUNT_VALUES[card.value]
        if card.is_ace:
            self.aces_seen += 1
        self.cards_seen += 1

    def reset(self, num_decks: int = 6) -> None:
        """Reset counts for a new shoe."""
        self.running_count = 0.0
        self.aces_seen = 0
        self.total_aces = 4 * num_decks
        self.cards_seen = 0
        self.total_cards = 52 * num_decks

    def get_true_count(self, decks_remaining: float) -> float:
        """True count = running count / decks remaining."""
        return self.running_count / decks_remaining

    def get_true_count_bin(self, decks_remaining: float,
                           tc_min: int = -5, tc_max: int = 15) -> int:
        """Discretize true count to integer bin."""
        tc = self.get_true_count(decks_remaining)
        return max(tc_min, min(tc_max, int(round(tc))))

    def get_ace_richness_bin(self, decks_remaining: float) -> int:
        """Classify remaining ace density as poor (0), normal (1), or rich (2).

        Expected aces per deck = 4. Compare actual remaining rate to expected.
        """
        aces_remaining = self.total_aces - self.aces_seen
        expected_per_deck = 4.0
        actual_per_deck = aces_remaining / max(decks_remaining, 0.5)

        if actual_per_deck < expected_per_deck - 1.0:
            return 0  # ace-poor
        elif actual_per_deck > expected_per_deck + 1.0:
            return 2  # ace-rich
        else:
            return 1  # normal

    def get_bet(self, decks_remaining: float,
                bet_unit: float = 1.0, bet_spread: float = 12.0) -> float:
        """Bet sizing with more aggressive spread than Hi-Lo.

        Uses both true count and ace richness for bet decisions.
        """
        tc = self.get_true_count(decks_remaining)
        ace_bin = self.get_ace_richness_bin(decks_remaining)

        if tc <= 1:
            return bet_unit

        # Base bet from count
        bet = (tc - 1) * bet_unit

        # Ace-rich shoes are more favorable (more blackjacks)
        if ace_bin == 2:
            bet *= 1.25
        elif ace_bin == 0:
            bet *= 0.8

        return min(bet, bet_unit * bet_spread)
