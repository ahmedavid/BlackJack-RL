"""Rule set for Blackjack — determines available actions and dealer behavior."""

from typing import List
from config import RuleConfig, ACTIONS
from environment.hand import Hand


class RuleSet:
    """Encapsulates game rules and determines available actions.

    Actions:
        0 = stand
        1 = hit
        2 = double down
        3 = split
        4 = surrender
    """

    def __init__(self, config: RuleConfig):
        self.config = config

    def get_available_actions(self, hand: Hand, is_first_action: bool) -> List[int]:
        """Return list of valid action indices for the current hand state."""
        if hand.is_bust or hand.stood:
            return []

        actions = [ACTIONS["stand"], ACTIONS["hit"]]

        # Double down: only on first two cards
        if is_first_action and len(hand.cards) == 2:
            # On split hands, only if double_after_split is enabled
            if not hand.is_split_hand or self.config.double_after_split:
                actions.append(ACTIONS["double"])

        # Split: only on first action with a pair
        if is_first_action and hand.can_split:
            actions.append(ACTIONS["split"])

        # Surrender: only on first action, not on split hands
        if (is_first_action and self.config.surrender_allowed
                and not hand.is_split_hand and len(hand.cards) == 2):
            actions.append(ACTIONS["surrender"])

        return sorted(actions)

    def dealer_should_hit(self, hand: Hand) -> bool:
        """Determine if the dealer must hit.

        Dealer always hits on hard 16 or below.
        If dealer_hits_soft_17 is enabled, dealer also hits on soft 17.
        """
        if hand.value < 17:
            return True
        if hand.value == 17 and hand.is_soft and self.config.dealer_hits_soft_17:
            return True
        return False
