"""Thorp's Hi-Lo point count system from 'Beat the Dealer'.

Card values:
    2-6:  +1  (low cards favor the dealer)
    7-9:   0  (neutral)
    10-A: -1  (high cards favor the player)

True count = running_count / decks_remaining
Bet sizing ramps up with positive true count.
"""

from environment.card import Card


class ThorpPointCount:
    """Hi-Lo card counting system with bet sizing."""

    # Count values by card value (index 0 unused, 1=Ace through 10)
    COUNT_VALUES = {
        1: -1,   # Ace
        2: +1,
        3: +1,
        4: +1,
        5: +1,
        6: +1,
        7: 0,
        8: 0,
        9: 0,
        10: -1,  # 10, J, Q, K
    }

    def __init__(self):
        self.running_count = 0

    def observe_card(self, card: Card) -> None:
        """Update running count after seeing a card."""
        self.running_count += self.COUNT_VALUES[card.value]

    def reset(self) -> None:
        """Reset count for a new shoe."""
        self.running_count = 0

    def get_running_count(self) -> int:
        return self.running_count

    def get_true_count(self, decks_remaining: float) -> float:
        """True count = running count / decks remaining."""
        return self.running_count / decks_remaining

    def get_true_count_bin(self, decks_remaining: float,
                           tc_min: int = -5, tc_max: int = 15) -> int:
        """Discretize true count to an integer bin, clamped to [tc_min, tc_max]."""
        tc = self.get_true_count(decks_remaining)
        return max(tc_min, min(tc_max, int(round(tc))))

    def get_bet(self, decks_remaining: float,
                bet_unit: float = 1.0, bet_spread: float = 12.0) -> float:
        """Determine bet size based on true count.

        Bet ramp:
            TC <= 1: minimum bet (1 unit)
            TC >= 2: (TC - 1) units, capped at bet_spread units
        """
        tc = self.get_true_count(decks_remaining)
        if tc <= 1:
            return bet_unit
        bet = (tc - 1) * bet_unit
        return min(bet, bet_unit * bet_spread)
