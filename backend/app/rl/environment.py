
from __future__ import annotations

import random
from typing import Any

from .policy import TabularRLPolicy


# ============================================================
# 1. TOOL COSTS
# ============================================================
# Simulation cost units, NOT real API prices.

COST = {
    "calculator": 0.05,
    "csv_analysis": 0.20,
    "document_qa": 0.30,
    "web_search": 0.70,
    "llm": 5.00,
}


# ============================================================
# 2. REWARD CONFIGURATION
# ============================================================

MAX_ATTEMPTS = 3

SUCCESS_REWARD = 12.0
FAILURE_PENALTY = -6.0

EARLY_STOP_PENALTY = -15.0
TERMINAL_STOP_REWARD = 10.0

MAX_ATTEMPTS_PENALTY = -10.0

LLM_UNNECESSARY_PENALTY = 2.5


# ============================================================
# 3. SYNTHETIC TOOL SUCCESS PROBABILITIES
# ============================================================
# Values represent:
# (simple, normal, complex)
#
# These are simulated probabilities for RL training.
# They are NOT real-world tool performance measurements.

SUCCESS_PROBABILITY = {
    "calculation": {
        "calculator": (0.99, 0.98, 0.94),
        "llm": (0.70, 0.78, 0.88),
        "csv_analysis": (0.10, 0.10, 0.10),
        "document_qa": (0.10, 0.10, 0.10),
        "web_search": (0.10, 0.10, 0.10),
    },

    "language": {
        "calculator": (0.10, 0.10, 0.10),
        "llm": (0.92, 0.95, 0.97),
        "csv_analysis": (0.10, 0.10, 0.10),
        "document_qa": (0.10, 0.10, 0.10),
        "web_search": (0.20, 0.25, 0.30),
    },

    "csv": {
        "calculator": (0.10, 0.10, 0.10),
        "llm": (0.50, 0.72, 0.90),
        "csv_analysis": (0.96, 0.94, 0.86),
        "document_qa": (0.10, 0.10, 0.10),
        "web_search": (0.20, 0.30, 0.40),
    },

    "document": {
        "calculator": (0.10, 0.10, 0.10),
        "llm": (0.55, 0.76, 0.92),
        "csv_analysis": (0.10, 0.10, 0.10),
        "document_qa": (0.92, 0.86, 0.72),
        "web_search": (0.20, 0.30, 0.45),
    },

    "web": {
        "calculator": (0.10, 0.10, 0.10),
        "llm": (0.45, 0.68, 0.88),
        "csv_analysis": (0.10, 0.10, 0.10),
        "document_qa": (0.10, 0.10, 0.10),
        "web_search": (0.93, 0.92, 0.86),
    },

    "general": {
        "calculator": (0.20, 0.20, 0.20),
        "llm": (0.82, 0.90, 0.96),
        "csv_analysis": (0.20, 0.25, 0.30),
        "document_qa": (0.20, 0.25, 0.30),
        "web_search": (0.30, 0.50, 0.70),
    },
}


class ToolSelectionEnvironment:
    """
    Synthetic RL Environment for Adaptive Tool Selection.

    The environment trains the Tool Selection Agent to learn
    which tool to use based on:

    - Task intent
    - Task complexity
    - Available input files
    - Remaining subtasks
    - Previous selected tool
    - Verification feedback
    - Number of attempts
    - Tool execution cost

    Supported algorithms:
    - Q-Learning
    - SARSA
    """

    def __init__(
        self,
        seed: int = 42,
        cost_weight: float = 1.0,
    ):
        self.rng = random.Random(seed)
        self.cost_weight = cost_weight

    # ========================================================
    # 4. HELPER METHODS
    # ========================================================

    @staticmethod
    def _specialized_tool(intent: str) -> str | None:

        mapping = {
            "calculation": "calculator",
            "csv": "csv_analysis",
            "document": "document_qa",
            "web": "web_search",
            "language": "llm",
        }

        return mapping.get(intent)

    @staticmethod
    def _probability(
        intent: str,
        complexity: str,
        tool: str,
    ) -> float:

        intent_table = SUCCESS_PROBABILITY.get(
            intent,
            SUCCESS_PROBABILITY["general"],
        )

        values = intent_table.get(
            tool,
            (0.10, 0.10, 0.10),
        )

        complexity_index = {
            "simple": 0,
            "normal": 1,
            "complex": 2,
        }.get(complexity, 1)

        return values[complexity_index]

    @staticmethod
    def _has_required_input(
        tool: str,
        has_csv: bool,
        has_document: bool,
    ) -> bool:

        if tool == "csv_analysis":
            return has_csv

        if tool == "document_qa":
            return has_document

        return True

    # ========================================================
    # 5. SINGLE EPISODE
    # ========================================================

    def episode(
        self,
        policy: TabularRLPolicy,
        intent: str,
        has_csv: bool = False,
        has_document: bool = False,
        remaining: int = 1,
        complexity: str = "normal",
        train: bool = True,
    ) -> dict[str, Any]:

        if remaining < 0:
            raise ValueError("remaining cannot be negative")

        # ----------------------------------------------------
        # Initial state
        # ----------------------------------------------------

        previous_tool = "none"
        verification = "pending"
        attempt = 0

        initial_remaining = remaining

        total_reward = 0.0
        total_cost = 0.0

        tool_calls = 0
        llm_calls = 0
        successful_calls = 0
        decisions = 0

        completed_subtasks = 0
        stopped_early = False

        state = policy.encode(
            intent=intent,
            has_csv=has_csv,
            has_document=has_document,
            remaining=remaining,
            previous_tool=previous_tool,
            verification=verification,
            attempt=attempt,
            complexity=complexity,
        )

        max_decisions = max(
            1,
            initial_remaining * MAX_ATTEMPTS + 1,
        )

        # SARSA must execute the exact action used in
        # the previous update's next-state calculation.
        pending_action = None

        # ----------------------------------------------------
        # Main episode loop
        # ----------------------------------------------------

        while decisions < max_decisions:

            allowed_actions = policy.valid_actions(state)

            # Reuse SARSA's previously selected next action.
            if pending_action is not None:

                action = pending_action
                pending_action = None

            else:

                action = policy.act(
                    state,
                    explore=train,
                    allowed_actions=allowed_actions,
                )

            decisions += 1

            # ------------------------------------------------
            # Terminal state
            # ------------------------------------------------

            if remaining == 0:

                reward = (
                    TERMINAL_STOP_REWARD
                    if action == "stop"
                    else -10.0
                )

                total_reward += reward

                policy.update(
                    state=state,
                    action=action,
                    reward=reward,
                    next_state=None,
                    next_action=None,
                    done=True,
                )

                break

            # ------------------------------------------------
            # Early STOP
            # ------------------------------------------------

            if action == "stop":

                reward = EARLY_STOP_PENALTY

                total_reward += reward
                stopped_early = True

                policy.update(
                    state=state,
                    action=action,
                    reward=reward,
                    next_state=None,
                    next_action=None,
                    done=True,
                )

                break

            # ------------------------------------------------
            # Validate action availability
            # ------------------------------------------------

            if action not in allowed_actions:

                raise RuntimeError(
                    f"Invalid action selected: {action}"
                )

            if not self._has_required_input(
                action,
                has_csv,
                has_document,
            ):

                raise RuntimeError(
                    f"Missing required input for tool: {action}"
                )

            # ------------------------------------------------
            # Execute simulated tool
            # ------------------------------------------------

            tool_calls += 1

            if action == "llm":
                llm_calls += 1

            cost = COST[action]

            total_cost += cost

            probability = self._probability(
                intent=intent,
                complexity=complexity,
                tool=action,
            )

            succeeded = (
                self.rng.random() < probability
            )

            # ------------------------------------------------
            # Calculate reward
            # ------------------------------------------------

            reward = -cost * self.cost_weight

            if succeeded:

                reward += SUCCESS_REWARD

                successful_calls += 1
                completed_subtasks += 1

                remaining -= 1

                previous_tool = action
                verification = "verified"
                attempt = 0

            else:

                reward += FAILURE_PENALTY

                previous_tool = action
                verification = "failed"

                attempt += 1

            # ------------------------------------------------
            # Penalize unnecessary LLM usage
            # ------------------------------------------------

            specialized = self._specialized_tool(intent)

            if (
                action == "llm"
                and complexity in ("simple", "normal")
                and specialized is not None
                and specialized != "llm"
                and self._has_required_input(
                    specialized,
                    has_csv,
                    has_document,
                )
            ):

                reward -= LLM_UNNECESSARY_PENALTY

            # ------------------------------------------------
            # Check maximum attempts
            # ------------------------------------------------

            done = False

            if (
                not succeeded
                and attempt >= MAX_ATTEMPTS
            ):

                reward += MAX_ATTEMPTS_PENALTY
                done = True

            # ------------------------------------------------
            # Build next state
            # ------------------------------------------------

            next_state = policy.encode(
                intent=intent,
                has_csv=has_csv,
                has_document=has_document,
                remaining=remaining,
                previous_tool=previous_tool,
                verification=verification,
                attempt=attempt,
                complexity=complexity,
            )

            next_allowed_actions = policy.valid_actions(
                next_state
            )

            # ------------------------------------------------
            # Select next action
            # ------------------------------------------------

            next_action = None

            if not done:

                next_action = policy.act(
                    next_state,
                    explore=train,
                    allowed_actions=next_allowed_actions,
                )

            # ------------------------------------------------
            # Update Q-table
            # ------------------------------------------------

            total_reward += reward

            policy.update(
                state=state,
                action=action,
                reward=reward,
                next_state=next_state,
                next_action=next_action,
                done=done,
                next_allowed_actions=next_allowed_actions,
            )

            if done:
                break

            # Move to next state.
            state = next_state

            # Preserve the exact next action for SARSA.
            pending_action = next_action

        # ====================================================
        # 6. EPSILON DECAY
        # ====================================================

        if train:
            policy.decay_epsilon()

        # ====================================================
        # 7. EPISODE RESULT
        # ====================================================

        task_success = (
            remaining == 0
            and not stopped_early
        )

        return {
            "task_success": task_success,

            "completed_subtasks": completed_subtasks,

            "initial_subtasks": initial_remaining,

            "remaining_subtasks": remaining,

            "total_reward": round(
                total_reward,
                4,
            ),

            "total_tool_cost": round(
                total_cost,
                4,
            ),

            "tool_calls": tool_calls,

            "llm_calls": llm_calls,

            "successful_calls": successful_calls,

            "llm_usage_rate": (
                llm_calls / tool_calls
                if tool_calls > 0
                else 0.0
            ),

            "decisions": decisions,

            "stopped_early": stopped_early,
        }
