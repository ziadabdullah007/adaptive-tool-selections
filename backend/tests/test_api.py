import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from fastapi.testclient import TestClient

from app.agents.tool_selection_agent import ToolSelectionAgent
from app.main import app
from app.orchestration.orchestrator import Orchestrator


class FakePolicy:
    """Deterministic test double implementing the real policy interface."""

    ACTIONS = (
        "calculator", "llm", "csv_analysis", "document_qa", "web_search", "stop"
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
        if state[4] == 0:
            return ("stop",)
        actions = list(self.ACTIONS)
        if not state[2]:
            actions.remove("csv_analysis")
        if not state[3]:
            actions.remove("document_qa")
        return tuple(actions)

    def act(self, state, explore=False, allowed_actions=None):
        if state[4] == 0:
            action = "stop"
        elif state[0] == "csv":
            action = "csv_analysis"
        elif state[0] == "calculation":
            action = "calculator"
        else:
            action = "llm"
        if allowed_actions and action not in allowed_actions:
            return "stop" if "stop" in allowed_actions else allowed_actions[0]
        return action

    def explain(self, state, selected_action=None, allowed_actions=None):
        action = selected_action or self.act(state, allowed_actions=allowed_actions)
        return {
            "algorithm": self.algorithm,
            "selected_action": action,
            "q_values": {action: 1.0},
            "ranked_actions": [{"action": action, "q_value": 1.0}],
            "state_visits": 1,
            "valid_actions": list(allowed_actions or self.ACTIONS),
        }


class FakePlanner:
    def plan(self, request, files=None):
        normalized = request.lower()
        if "csv" in normalized or "dataset" in normalized:
            subtask = {
                "goal": "Summarize the uploaded CSV dataset",
                "intent": "csv",
                "input": "Summarize the dataset",
                "complexity": "normal",
                "depends_on": [],
                "completion_criteria": ["CSV summary is returned"],
            }
        else:
            subtask = {
                "goal": "Calculate 12 * 2",
                "intent": "calculation",
                "input": "12 * 2",
                "complexity": "simple",
                "depends_on": [],
                "completion_criteria": ["A numeric result is returned"],
            }
        return {
            "goal": request,
            "subtasks": [{"id": "step_1", **subtask}],
            "completion_criteria": ["All steps are verified"],
        }


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.orchestrator = Orchestrator(
            planner=FakePlanner(),
            selector=ToolSelectionAgent(FakePolicy(), enable_shap=False),
        )
        self.orchestrator_factory = patch(
            "app.api.routes.tasks._orchestrator",
            return_value=self.orchestrator,
        )
        self.orchestrator_factory.start()
        self.addCleanup(self.orchestrator_factory.stop)

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")

    def test_task_run_calculator(self):
        response = self.client.post(
            "/api/tasks/run",
            data={"task": "Calculate 12 times 2", "algorithm": "q_learning"},
        )
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertTrue(body["completed"])
        self.assertEqual(body["algorithm"], "q_learning")
        self.assertEqual(body["execution_trace"][0]["selected_tool"], "calculator")
        self.assertEqual(body["execution_trace"][0]["tool_result"]["output"], 24)
        self.assertEqual(body["execution_trace"][0]["verification"]["status"], "VERIFIED")
        self.assertIn("shap", body["execution_trace"][0]["decision_explanation"])

    def test_task_run_csv_upload(self):
        csv_content = b"name,score\nAli,90\nMona,95\n"
        response = self.client.post(
            "/api/tasks/run",
            data={"task": "Analyze this CSV dataset", "algorithm": "sarsa"},
            files={"files": ("scores.csv", csv_content, "text/csv")},
        )
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertTrue(body["completed"])
        self.assertEqual(body["algorithm"], "sarsa")
        record = body["execution_trace"][0]
        self.assertEqual(record["selected_tool"], "csv_analysis")
        self.assertEqual(record["verification"]["status"], "VERIFIED")
        self.assertEqual(record["tool_result"]["output"]["rows"], 2)

    def test_rejects_unsupported_algorithm(self):
        response = self.client.post(
            "/api/tasks/run",
            data={"task": "Calculate 1 + 1", "algorithm": "random"},
        )
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
