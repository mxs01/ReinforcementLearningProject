"""
@fileoverview: This module implements a classic matchmaker that samples opponents based on ELO scores and a payoff matrix.
@module: league.matchmaking.matchmaker
@description: The ClassicMatchmaker class extends the AbstractMatchmaker to provide a specific implementation for sampling opponents in a league-based training setting.
"""

from typing import Optional
from league.matchmaking.base import AbstractMatchmaker
from league.matchmaking.elo_scorer import EloScorer
from league.matchmaking.payoff_matrix import PayOffMatrix
import random
from league.orchestrator.role_wrapper import AgentRole


class ClassicMatchmaker(AbstractMatchmaker):
    def __init__(
        self,
        main_agent_id: int,
        scorer: EloScorer,
        payoff_matrix: PayOffMatrix,
        epsilon_pfsp: float = 0.8,
        opponent_sticky_prob: float = 0.3,
    ):
        """Classic matchmaker with opponent stickiness to smooth transitions.

        Args:
            main_agent_id: ID of the main agent.
            scorer: ELO scorer instance.
            payoff_matrix: Payoff matrix instance.
            epsilon_pfsp: Probability of using PFSP vs ELO matching.
            opponent_sticky_prob: Probability of re-using the previous opponent
                to reduce non-stationarity shocks from abrupt opponent switches.
                Set to 0.0 to disable stickiness.
        """
        super().__init__(main_agent_id=main_agent_id, scorer=scorer, payoff_matrix=payoff_matrix, epsilon_pfsp=epsilon_pfsp)
        self.opponent_sticky_prob = opponent_sticky_prob
        # Per-caller stickiness to prevent cross-role contamination.
        # Previously a single _last_opponent_id was shared: when main_exploiter
        # set it to main_agent_id, the next main_agent call could replay against
        # the live training agent instead of a snapshot.
        self._last_opponent_by_caller: dict[int, int] = {}
        self._banned_for_main: set[int] = set()
        self._weak_baseline_id: int | None = None
        self._strong_baseline_id: int | None = None
        self._main_baseline_mix: bool = False
        self._main_baseline_weak_pct: float = 0.0
        self._main_baseline_strong_pct: float = 0.0
        self._main_bandpass_enabled = False
        self._main_bandpass_low = 0.3
        self._main_bandpass_high = 0.7
        self._main_bandpass_alpha = 2.0
        self._main_live_exploiter_id: int | None = None
        self._main_live_exploiter_pct: float = 0.0

    def sample_opponent(self, role: Optional[AgentRole] = None, agent_id: Optional[int] = None) -> tuple[int, int]:
        caller_id = agent_id if agent_id is not None else self.main_agent_id
        def _banned(opponent_id: int) -> bool:
            return caller_id == self.main_agent_id and opponent_id in self._banned_for_main
        
        # 0) Optional: MAIN plays against live exploiter with fixed probability
        if (
            caller_id == self.main_agent_id
            and self._main_live_exploiter_id is not None
            and self._main_live_exploiter_pct > 0.0
        ):
            if random.random() < self._main_live_exploiter_pct:
                if not _banned(self._main_live_exploiter_id):
                    return caller_id, self._main_live_exploiter_id
        
        # --- Stable baseline mix for MAIN only ---
        if (
            self._main_baseline_mix
            and caller_id == self.main_agent_id
            and self._weak_baseline_id is not None
            and self._strong_baseline_id is not None
        ):
            r = random.random()
            if r < self._main_baseline_weak_pct:
                return caller_id, self._weak_baseline_id
            if r < self._main_baseline_weak_pct + self._main_baseline_strong_pct:
                return caller_id, self._strong_baseline_id
        # --- end baseline mix ---
        
        # --- bandpass-filter ---
        if self._main_bandpass_enabled and caller_id == self.main_agent_id:
            pm = self.get_payoff_matrix()
            candidates = pm.list_opponents_with_wr()

            band = [(oid, wr) for (oid, wr) in candidates
                    if self._main_bandpass_low <= wr <= self._main_bandpass_high]

            if band:
                weights = []
                ids = []
                for oid, wr in band:
                    base = max(0.0, 1.0 - (abs(wr - 0.5) / 0.5))
                    w = base ** self._main_bandpass_alpha
                    if w > 0:
                        ids.append(oid)
                        weights.append(w)

                if ids:
                    opp = random.choices(ids, weights=weights, k=1)[0]
                    if not _banned(opp):
                        self._last_opponent_by_caller[caller_id] = opp
                        return caller_id, opp
        # --- bandpass-filter end ---       

        if role is not None and role == AgentRole.MAIN_EXPLOITER:
            return caller_id, self.main_agent_id

        # Opponent stickiness: with some probability, keep the same opponent
        # to reduce non-stationarity shocks from abrupt opponent switches
        last_opp = self._last_opponent_by_caller.get(caller_id)
        if last_opp is not None and self.opponent_sticky_prob > 0.0 and random.random() < self.opponent_sticky_prob:
            if not _banned(last_opp):
                return caller_id, last_opp

        sampled = random.random()
        if self.epsilon_pfsp < sampled:
            try:
                result = self.scorer.get_most_similar_elo_id(self.main_agent_id)
                if not _banned(result[1]):
                    self._last_opponent_by_caller[caller_id] = result[1]
                    return result
                self._last_opponent_by_caller[caller_id] = result[1]
                return result
            except RuntimeError:
                pass
        # --- PFSP sampling ---
        # Keep main-branch behavior when no bans are active:
        # exactly one payoff_matrix.sample_match() call.
        if caller_id != self.main_agent_id or not self._banned_for_main:
            agent_id_sampled, opponent_id = self.payoff_matrix.sample_match()
            if opponent_id is None:
                self._last_opponent_by_caller[caller_id] = agent_id_sampled
                return agent_id_sampled, agent_id_sampled
            self._last_opponent_by_caller[caller_id] = opponent_id
            return agent_id_sampled, opponent_id

        # If bans are active for MAIN, try a few times to find a non-banned opponent.
        for _ in range(10):
            agent_id_sampled, opponent_id = self.payoff_matrix.sample_match()
            if opponent_id is None:
                opponent_id = agent_id_sampled
                agent_id_sampled = opponent_id
            if not _banned(opponent_id):
                self._last_opponent_by_caller[caller_id] = opponent_id
                return agent_id_sampled, opponent_id

        # fallback (should never happen)
        self._last_opponent_by_caller[caller_id] = caller_id
        return caller_id, caller_id

    def set_banned_for_main(self, banned_ids: list[int]) -> None:
        self._banned_for_main = set(int(x) for x in banned_ids if x is not None)

    def set_main_baseline_mix(
        self,
        enabled: bool,
        weak_id: int | None,
        strong_id: int | None,
        weak_pct: float,
        strong_pct: float,
    ) -> None:
        self._main_baseline_mix = bool(enabled)
        self._weak_baseline_id = weak_id
        self._strong_baseline_id = strong_id
        self._main_baseline_weak_pct = float(weak_pct)
        self._main_baseline_strong_pct = float(strong_pct)

    def set_main_bandpass_sampling(self, enabled: bool, low: float, high: float, alpha: float) -> None:
        self._main_bandpass_enabled = bool(enabled)
        self._main_bandpass_low = float(low)
        self._main_bandpass_high = float(high)
        self._main_bandpass_alpha = float(alpha)

    def set_main_live_exploiter(self, exploiter_id: int | None, pct: float) -> None:
        self._main_live_exploiter_id = exploiter_id
        self._main_live_exploiter_pct = float(pct)
