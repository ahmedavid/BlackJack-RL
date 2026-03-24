"""Card and Shoe classes for the Blackjack environment.

A Shoe holds multiple shuffled decks and deals cards one at a time.
It tracks dealt cards so card counting systems can observe them.
"""

import numpy as np
from typing import List


class Card:
    """A single playing card.

    Attributes:
        rank: Integer 1-13 (1=Ace, 2-10=pip, 11=Jack, 12=Queen, 13=King).
    """

    def __init__(self, rank: int):
        assert 1 <= rank <= 13, f"Invalid rank: {rank}"
        self.rank = rank

    @property
    def value(self) -> int:
        """Blackjack value: face cards = 10, ace = 1 (soft handling in Hand)."""
        if self.rank >= 10:
            return 10
        return self.rank

    @property
    def is_ace(self) -> bool:
        return self.rank == 1

    def __repr__(self) -> str:
        names = {1: 'A', 11: 'J', 12: 'Q', 13: 'K'}
        return names.get(self.rank, str(self.rank))


class Shoe:
    """Multi-deck shoe that deals cards and tracks what has been dealt.

    Attributes:
        num_decks: Number of standard 52-card decks in the shoe.
    """

    def __init__(self, num_decks: int = 6, rng: np.random.Generator = None):
        self.num_decks = num_decks
        self.rng = rng or np.random.default_rng()
        self._build_and_shuffle()

    def _build_and_shuffle(self) -> None:
        """Create a full shoe and shuffle it."""
        # 4 suits per deck, ranks 1-13
        ranks = list(range(1, 14)) * 4 * self.num_decks
        self.rng.shuffle(ranks)
        self._cards = [Card(r) for r in ranks]
        self._position = 0  # next card to deal
        self.dealt_cards: List[Card] = []

    def shuffle(self) -> None:
        """Reshuffle the entire shoe."""
        self._build_and_shuffle()

    def deal(self) -> Card:
        """Deal the next card from the shoe."""
        card = self._cards[self._position]
        self._position += 1
        self.dealt_cards.append(card)
        return card

    def needs_reshuffle(self, min_cards: int) -> bool:
        """Check if the shoe needs reshuffling (not enough cards left)."""
        return self.remaining < min_cards

    @property
    def remaining(self) -> int:
        """Number of undealt cards."""
        return len(self._cards) - self._position

    @property
    def decks_remaining(self) -> float:
        """Estimated decks remaining (for true count calculation)."""
        return max(self.remaining / 52.0, 0.5)  # floor at 0.5 to avoid division issues
