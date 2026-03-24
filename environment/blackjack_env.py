"""Blackjack environment implementing full game logic.

Supports hit, stand, double down, split, and surrender.
Handles multi-hand play from splits via an internal hand queue.

Usage:
    env = BlackjackEnv(rule_config)
    state, done = env.reset(bet=1.0)
    while not done:
        action = agent.select_action(state, env.get_available_actions())
        state, reward, done, info = env.step(action)
"""

from typing import Tuple, List, Dict, Optional
from collections import deque
import numpy as np

from config import RuleConfig, ACTIONS
from environment.card import Shoe
from environment.hand import Hand
from environment.rules import RuleSet


# Maximum number of hands from splitting (original + 3 splits)
MAX_HANDS = 4


class BlackjackEnv:
    """Full Blackjack game environment for RL training.

    The environment manages dealing, player actions, dealer play,
    and reward calculation. Splits are handled via an internal queue
    of hands — the agent sees each sub-hand as a separate decision
    sequence through the step() interface.
    """

    def __init__(self, rule_config: RuleConfig, rng: np.random.Generator = None):
        self.rules = RuleSet(rule_config)
        self.config = rule_config
        self.rng = rng or np.random.default_rng()
        self.shoe = Shoe(rule_config.num_decks, self.rng)

        # Game state
        self.dealer_hand: Optional[Hand] = None
        self.current_hand: Optional[Hand] = None
        self._hand_queue: deque = deque()
        self._finished_hands: List[Hand] = []
        self._is_first_action = True
        self._total_hands_created = 0
        self._episode_done = False

    def reset(self, bet: float = 1.0) -> Tuple[dict, bool]:
        """Start a new hand. Reshuffles shoe if needed.

        Returns:
            (state_dict, done): done is True if the hand resolves immediately
                                (e.g., dealer or player has natural blackjack).
        """
        # Reshuffle if needed
        if self.shoe.needs_reshuffle(self.config.min_cards_before_reshuffle):
            self.shoe.shuffle()

        # Reset game state
        self._hand_queue.clear()
        self._finished_hands.clear()
        self._episode_done = False
        self._total_hands_created = 1

        # Deal initial cards: player, dealer, player, dealer
        player_hand = Hand(bet=bet)
        self.dealer_hand = Hand()

        player_hand.add_card(self.shoe.deal())
        self.dealer_hand.add_card(self.shoe.deal())
        player_hand.add_card(self.shoe.deal())
        self.dealer_hand.add_card(self.shoe.deal())  # hole card

        self.current_hand = player_hand
        self._is_first_action = True

        # Check for naturals
        player_bj = player_hand.is_blackjack
        dealer_bj = self.dealer_hand.is_blackjack

        if player_bj or dealer_bj:
            self._episode_done = True
            if player_bj and dealer_bj:
                reward = 0.0  # push
            elif player_bj:
                reward = bet * self.config.blackjack_payout
            else:
                reward = -bet
            return self.get_state(), True

        return self.get_state(), False

    def step(self, action: int) -> Tuple[dict, float, bool, dict]:
        """Execute an action on the current hand.

        Args:
            action: Action index (0=stand, 1=hit, 2=double, 3=split, 4=surrender).

        Returns:
            (next_state, reward, done, info)
            reward is 0 for non-terminal steps, final payoff at episode end.
        """
        assert not self._episode_done, "Episode is done, call reset()"

        info = {"action": action}

        if action == ACTIONS["stand"]:
            self._handle_stand()

        elif action == ACTIONS["hit"]:
            self._handle_hit()

        elif action == ACTIONS["double"]:
            self._handle_double()

        elif action == ACTIONS["split"]:
            self._handle_split()

        elif action == ACTIONS["surrender"]:
            self._handle_surrender()

        # Check if current hand is done (bust or stood)
        if self.current_hand.is_bust or self.current_hand.stood:
            self._finished_hands.append(self.current_hand)
            # Move to next hand in queue if any
            if self._hand_queue:
                self.current_hand = self._hand_queue.popleft()
                self._is_first_action = True
                # Deal second card to split hands that only have one card
                if self.current_hand.is_split_hand and len(self.current_hand.cards) == 1:
                    self.current_hand.add_card(self.shoe.deal())
                    # Split aces get only one card — auto-stand
                    if self.current_hand.cards[0].is_ace:
                        self.current_hand.stood = True
                        return self._finalize_or_continue()
                return self.get_state(), 0.0, False, info
            else:
                # All hands finished — dealer plays and we calculate reward
                return self._resolve_episode(info)

        return self.get_state(), 0.0, False, info

    def _handle_stand(self) -> None:
        self.current_hand.stood = True

    def _handle_hit(self) -> None:
        self.current_hand.add_card(self.shoe.deal())
        self._is_first_action = False

    def _handle_double(self) -> None:
        self.current_hand.is_doubled = True
        self.current_hand.bet *= 2
        self.current_hand.add_card(self.shoe.deal())
        self.current_hand.stood = True  # only one card on double

    def _handle_split(self) -> None:
        hand = self.current_hand
        card1 = hand.cards[0]
        card2 = hand.cards[1]
        bet = hand.bet  # each split hand gets the same bet as the original

        # Create two new hands
        hand1 = Hand(bet=bet)
        hand1.add_card(card1)
        hand1.add_card(self.shoe.deal())
        hand1.is_split_hand = True

        hand2 = Hand(bet=bet)
        hand2.add_card(card2)
        hand2.is_split_hand = True
        # hand2 gets its second card when it becomes current
        # unless it's an ace split (handled in step)

        self._total_hands_created += 1

        # If splitting aces, each hand gets exactly one more card
        if card1.is_ace:
            hand2.add_card(self.shoe.deal())
            hand1.stood = True
            hand2.stood = True

        self.current_hand = hand1
        self._hand_queue.append(hand2)
        self._is_first_action = True

    def _handle_surrender(self) -> None:
        self.current_hand.stood = True
        self.current_hand._surrendered = True

    def _finalize_or_continue(self) -> Tuple[dict, float, bool, dict]:
        """After finishing a hand, continue to next or resolve episode."""
        self._finished_hands.append(self.current_hand)
        if self._hand_queue:
            self.current_hand = self._hand_queue.popleft()
            self._is_first_action = True
            # Deal second card to split hands that only have one card
            if self.current_hand.is_split_hand and len(self.current_hand.cards) == 1:
                self.current_hand.add_card(self.shoe.deal())
                if self.current_hand.cards[0].is_ace:
                    self.current_hand.stood = True
                    return self._finalize_or_continue()
            return self.get_state(), 0.0, False, {}
        else:
            return self._resolve_episode({})

    def _resolve_episode(self, info: dict) -> Tuple[dict, float, bool, dict]:
        """Dealer plays out, calculate total reward across all hands."""
        self._episode_done = True

        # Check if all player hands busted or surrendered
        all_busted = all(
            h.is_bust or getattr(h, '_surrendered', False)
            for h in self._finished_hands
        )

        if not all_busted:
            # Dealer plays
            while self.rules.dealer_should_hit(self.dealer_hand):
                self.dealer_hand.add_card(self.shoe.deal())

        # Calculate total reward
        total_reward = 0.0
        for hand in self._finished_hands:
            total_reward += self._hand_reward(hand)

        info["dealer_value"] = self.dealer_hand.value
        info["num_hands"] = len(self._finished_hands)
        return self.get_state(), total_reward, True, info

    def _hand_reward(self, hand: Hand) -> float:
        """Calculate reward for a single finished hand."""
        # Surrendered: lose half the original bet
        if getattr(hand, '_surrendered', False):
            return -hand.bet / 2

        bet = hand.bet

        # Player busted
        if hand.is_bust:
            return -bet

        player_val = hand.value
        dealer_val = self.dealer_hand.value

        # Dealer busted
        if self.dealer_hand.is_bust:
            return bet

        # Compare
        if player_val > dealer_val:
            return bet
        elif player_val < dealer_val:
            return -bet
        else:
            return 0.0  # push

    def get_available_actions(self) -> List[int]:
        """Valid actions for the current hand."""
        if self._episode_done:
            return []
        actions = self.rules.get_available_actions(
            self.current_hand, self._is_first_action
        )
        # Remove split if we've reached the maximum number of hands
        if self._total_hands_created >= MAX_HANDS and ACTIONS["split"] in actions:
            actions.remove(ACTIONS["split"])
        return actions

    def get_state(self) -> dict:
        """Current observation state."""
        hand = self.current_hand
        can_split = (hand.can_split and self._is_first_action
                     and self._total_hands_created < MAX_HANDS)
        return {
            "player_sum": hand.value,
            "dealer_upcard": self.dealer_hand.cards[0].value,
            "usable_ace": hand.usable_ace,
            "can_split": can_split,
            "can_double": ACTIONS["double"] in self.get_available_actions(),
            "can_surrender": ACTIONS["surrender"] in self.get_available_actions(),
            "is_split_hand": hand.is_split_hand,
            "pair_value": hand.pair_value if can_split else 0,
        }

    @property
    def dealer_upcard(self) -> int:
        """Dealer's face-up card value."""
        return self.dealer_hand.cards[0].value


def state_to_key(state: dict, true_count_bin: int = None,
                 ace_richness_bin: int = None) -> tuple:
    """Convert state dict to a hashable key for Q-table lookup.

    Basic key: (player_sum, dealer_upcard, usable_ace, pair_value)
        pair_value: 0 if not a pair, else the card value (2-10, 1=Ace)
        This separates pair states (where split is possible) from
        non-pair states with the same sum.

    With counting: adds true_count_bin
    With advanced counting: adds true_count_bin and ace_richness_bin
    """
    pair_val = state.get("pair_value", 0) if state.get("can_split", False) else 0
    key = (state["player_sum"], state["dealer_upcard"], state["usable_ace"], pair_val)
    if true_count_bin is not None:
        key += (true_count_bin,)
    if ace_richness_bin is not None:
        key += (ace_richness_bin,)
    return key
