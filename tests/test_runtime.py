import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import tempfile
import unittest
from pathlib import Path

from runtime.tool_registry import calculator_tool, csv_analysis_tool, document_qa_tool
from runtime.rl_training import TabularAgent, train_both
from runtime.agent import AdaptiveToolAgent

class RuntimeTests(unittest.TestCase):
    def test_calculator_safe_math(self):
        self.assertEqual(calculator_tool("12 * (3 + 2)")["output"], 60)
        with self.assertRaises((ValueError, SyntaxError)):
            calculator_tool("__import__('os').system('echo unsafe')")

    def test_csv_analysis(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sales.csv"
            path.write_text("sales,units\n10,1\n20,2\n", encoding="utf-8")
            result = csv_analysis_tool(path, "total sales")
            self.assertTrue(result["success"])
            self.assertEqual(result["output"]["rows"], 2)
            self.assertEqual(result["output"]["requested_calculation"]["sum"], 30)

    def test_document_retrieval(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "policy.txt"
            path.write_text("Cancellation is allowed within thirty days.\nPayments are due monthly.", encoding="utf-8")
            result = document_qa_tool(path, "What is the cancellation period?")
            self.assertTrue(result["success"])
            self.assertIn("thirty days", result["output"]["retrieved_passages"][0]["text"])

    def test_both_algorithms_train_and_save(self):
        with tempfile.TemporaryDirectory() as folder:
            train_both(folder, episodes=1000, seed=7)
            for name in ("q_learning", "sarsa"):
                agent = TabularAgent.load(Path(folder) / f"{name}_policy.json")
                self.assertEqual(agent.explain(agent.state("csv"))["selected_tool"], "csv_analysis")
                self.assertEqual(agent.explain(agent.state("document"))["selected_tool"], "document_qa")

    def test_intent_routing(self):
        self.assertEqual(AdaptiveToolAgent.infer_task_kind("calculate 12 * 5", None), "calculation")
        self.assertEqual(AdaptiveToolAgent.infer_task_kind("analyze this", "sales.csv"), "csv")
        self.assertEqual(AdaptiveToolAgent.infer_task_kind("summarize this", "policy.pdf"), "document")

    def test_live_agent_executes_selected_calculator(self):
        with tempfile.TemporaryDirectory() as folder:
            train_both(folder, episodes=1500, seed=9)
            policy = TabularAgent.load(Path(folder) / "q_learning_policy.json")
            result = AdaptiveToolAgent(policy).run("Please calculate 12 * 5")
            self.assertEqual(result["selected_tool"], "calculator")
            self.assertEqual(result["result"]["output"], 60)
            self.assertTrue(result["verification"]["verified"])

    def test_multi_file_runs_each_file_tool_without_llm_config(self):
        with tempfile.TemporaryDirectory() as folder:
            train_both(folder, episodes=1500, seed=10)
            policy = TabularAgent.load(Path(folder) / "q_learning_policy.json")
            csv_path = Path(folder) / "sales.csv"
            doc_path = Path(folder) / "policy.txt"
            csv_path.write_text("sales\n10\n20\n", encoding="utf-8")
            doc_path.write_text("Cancellation is allowed within thirty days.", encoding="utf-8")
            result = AdaptiveToolAgent(policy).run_multi("Review the sales and policy documents", [str(csv_path), str(doc_path)])
            self.assertTrue(result["multi_step"])
            self.assertEqual([step["selected_tool"] for step in result["steps"]], ["csv_analysis", "document_qa"])
            self.assertTrue(result["verified"])

if __name__ == "__main__": unittest.main()
