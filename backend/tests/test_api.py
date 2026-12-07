import sys, unittest
from unittest.mock import patch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'backend'))
from fastapi.testclient import TestClient
from app.main import app


class FakePolicy:
    ACTIONS = (
        "calculator",
        "llm",
        "csv_analysis",
        "document_qa",
        "web_search",
        "stop",
    )

    def __init__(self, algorithm="q_learning"):
        self.algorithm = algorithm

    def encode(
        self,
        intent,
        has_csv,
        has_document,
        remaining,
        previous_tool,
        verification,
        attempt,
        complexity="normal",
    ):
        return (
            intent,
            complexity,
            int(has_csv),
            int(has_document),
            min(max(remaining, 0), 3),
            previous_tool,
            str(verification).lower(),
            min(max(attempt, 0), 3),
        )

    def valid_actions(self, state):
        remaining = state[4]
        has_csv = bool(state[2])
        has_document = bool(state[3])

        if remaining == 0:
            return ("stop",)

        actions = [
            "calculator",
            "llm",
            "csv_analysis",
            "document_qa",
            "web_search",
            "stop",
        ]

        if not has_csv:
            actions.remove("csv_analysis")

        if not has_document:
            actions.remove("document_qa")

        return tuple(actions)

    def act(
        self,
        state,
        explore=False,
        allowed_actions=None,
    ):
        intent = state[0]

        if state[4] == 0:
            action = "stop"

        elif intent == "csv":
            action = "csv_analysis"

        elif intent == "calculation":
            action = "calculator"

        else:
            action = "llm"

        if allowed_actions and action not in allowed_actions:
            action = "stop" if "stop" in allowed_actions else allowed_actions[0]

        return action

    def explain(
        self,
        state,
        selected_action=None,
        allowed_actions=None,
    ):
        action = selected_action or self.act(
            state,
            explore=False,
            allowed_actions=allowed_actions,
        )

        return {
            "algorithm": self.algorithm,
            "selected_action": action,
            "q_values": {
                action: 1.0
            },
            "ranked_actions": [
                {
                    "action": action,
                    "q_value": 1.0,
                }
            ],
            "state_visits": 1,
            "valid_actions": list(allowed_actions or self.ACTIONS),
        }

if __name__=='__main__': unittest.main()
