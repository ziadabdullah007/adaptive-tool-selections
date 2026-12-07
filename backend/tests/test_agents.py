import sys, tempfile, unittest
from unittest.mock import patch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'backend'))
from app.agents.planner_agent import PlannerAgent
from app.agents.verification_agent import VerificationAgent
from app.rl.policy import TabularRLPolicy
from app.rl.environment import ToolSelectionEnvironment
from app.tools.calculator import calculate
from app.agents.tool_selection_agent import ToolSelectionAgent

class NewArchitectureTests(unittest.TestCase):
    @patch('app.agents.planner_agent.generate_text')
    def test_planner_uses_llm_and_does_not_assign_tools(self, mock_generate):
        mock_generate.return_value='{"subtasks":[{"goal":"Calculate 4 * 5","intent":"calculation","depends_on":[],"completion_criteria":["A numeric result is returned"]},{"goal":"Summarize the result","intent":"language","depends_on":["step_1"],"completion_criteria":["A summary is returned"]}],"completion_criteria":["Both steps are verified"]}'
        plan=PlannerAgent().plan('Calculate 4 * 5 and then summarize the result')
        self.assertEqual(len(plan['subtasks']),2)
        self.assertTrue(all('tool' not in x for x in plan['subtasks']))
        self.assertEqual(plan['subtasks'][0]['input'], plan['subtasks'][0]['goal'])
        self.assertEqual(plan['subtasks'][0]['complexity'], 'normal')
        mock_generate.assert_called_once()
    def test_verification_tristate(self):
        v=VerificationAgent()
        goal={'goal':'calculate 4*5'}
        self.assertEqual(v.verify({'tool':'calculator','success':True,'output':20,'execution_time':.01},goal)['status'],'VERIFIED')
        self.assertEqual(v.verify({'tool':'calculator','success':False,'output':None,'execution_time':.01},goal)['status'],'FAILED')
        self.assertEqual(v.verify({'tool':'calculator','success':True,'output':20},goal)['status'],'UNCERTAIN')
        self.assertEqual(v.verify({'tool':'document_qa','success':True,'output':{'file':'x.pdf','retrieved_passages':[]},'execution_time':.01},goal)['status'],'UNCERTAIN')
    def test_policy_algorithms_train_and_save(self):
        for algorithm in ('q_learning','sarsa'):
            p=TabularRLPolicy(algorithm,seed=3)
            env=ToolSelectionEnvironment(3)
            for intent in ('calculation','language','csv','document','web'):
                for _ in range(1200): env.episode(p,intent,has_csv=intent=='csv',has_document=intent=='document',remaining=1,train=True)
            state=p.encode('calculation',False,False,1,'none','pending',0)
            self.assertIn(p.act(state),('calculator','llm','csv_analysis','document_qa','web_search','stop'))
            with tempfile.TemporaryDirectory() as d:
                path=Path(d)/'policy.json';p.save(path);loaded=TabularRLPolicy.load(path)
                self.assertEqual(loaded.algorithm,algorithm)

    def test_saved_policies_select_specialized_tools(self):
        project_root = Path(__file__).resolve().parents[2]
        for algorithm in ("q_learning", "sarsa"):
            policy = TabularRLPolicy.load(
                project_root / "artifacts" / "models" / f"{algorithm}_policy.json"
            )
            selector = ToolSelectionAgent(policy, enable_shap=False)

            selected, _, _ = selector.decide(
                {"intent": "calculation", "complexity": "normal", "goal": "calculate", "input": "2+2"},
                [],
                remaining=1,
            )
            self.assertEqual(selected, "calculator")

            selected, _, _ = selector.decide(
                {"intent": "csv", "complexity": "normal", "goal": "analyze", "input": "summarize"},
                [{"name": "data.csv", "path": "data.csv", "category": "csv"}],
                remaining=1,
            )
            self.assertEqual(selected, "csv_analysis")

    def test_calculator(self): self.assertEqual(calculate('12*(3+2)')['output'],60)

if __name__=='__main__': unittest.main()
