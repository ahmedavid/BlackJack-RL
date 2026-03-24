"""Hand class for tracking a player's or dealer's cards in Blackjack."""

from typing import List
from environment.card import Card


class Hand:
    """A blackjack hand consisting of one or more cards.

    Tracks the cards, their total value (with soft/hard ace logic),
    and metadata for split/double states.
    """

    def __init__(self, bet: float = 1.0):
        self.cards: List[Card] = []
        self.bet = bet
        self.is_split_hand = False
        self.is_doubled = False
        self.stood = False  # player chose to stand

    def add_card(self, card: Card) -> None:
        self.cards.append(card)

    @property
    def value(self) -> int:
        """Best hand value (highest <= 21, or lowest bust value)."""
        total = sum(c.value for c in self.cards)
        # Try using one ace as 11
        if self._has_ace and total + 10 <= 21:
            return total + 10
        return total

    @property
    def is_soft(self) -> bool:
        """True if the hand has a usable ace (counted as 11)."""
        total = sum(c.value for c in self.cards)
        return self._has_ace and total + 10 <= 21

    @property
    def usable_ace(self) -> bool:
        """Alias for is_soft."""
        return self.is_soft

    @property
    def is_bust(self) -> bool:
        return self.value > 21

    @property
    def is_blackjack(self) -> bool:
        """Natural blackjack: exactly two cards totaling 21, not from a split."""
        return len(self.cards) == 2 and self.value == 21 and not self.is_split_hand

    @property
    def can_split(self) -> bool:
        """Can split if exactly two cards with the same value."""
        return len(self.cards) == 2 and self.cards[0].value == self.cards[1].value

    @property
    def pair_value(self) -> int:
        """Value of the paired card (only meaningful when can_split is True)."""
        if self.can_split:
            return self.cards[0].value
        return 0

    @property
    def num_cards(self) -> int:
        return len(self.cards)

    @property
    def _has_ace(self) -> bool:
        return any(c.is_ace for c in self.cards)

    def __repr__(self) -> str:
        cards_str = " ".join(repr(c) for c in self.cards)
        return f"Hand([{cards_str}] = {self.value}{'s' if self.is_soft else 'h'})"
