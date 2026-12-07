import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import unittest
from environment.environment import Environment
from environment.task_generator import TaskGenerator
from shared.constants import TOOL_NAMES
class Tests(unittest.TestCase):
    def env(self,**kwargs):
        return Environment(seed=4,tool_config={n:dict(success_probability=1,incomplete_probability=0) for n in TOOL_NAMES},**kwargs)
    def test_categories(self):
        for category in ('calculation','information_retrieval','structured_query','multi_step'):
            e=self.env(); s=e.reset(category=category)
            for sub in e.task['subtasks']:
                s,r,d,i=e.step(dict(action_type='tool',tool_name=sub['tool_name'],input=sub['input'])); self.assertTrue(i['correct'])
            self.assertEqual(s['task_progress'],1); self.assertTrue(e.step({'action_type':'stop'})[3]['task_success'])
    def test_failure_retry(self):
        e=Environment(seed=1,tool_config={'calculator':{'failure_probability':1}}); e.reset(category='calculation'); a=dict(action_type='tool',tool_name='calculator',input=e.current_subtask()['input']); self.assertEqual(e.step(a)[3]['reason'],'failed'); self.assertEqual(e.step({'action_type':'retry'})[3]['reason'],'failed')
    def test_incomplete(self):
        e=Environment(tool_config={'calculator':dict(success_probability=1,incomplete_probability=1)}); e.reset(category='calculation'); self.assertEqual(e.step(dict(action_type='tool',tool_name='calculator',input=e.current_subtask()['input']))[3]['reason'],'incomplete')
    def test_invalid_budget(self):
        e=self.env(budget=.01); e.reset(category='calculation'); self.assertTrue(e.step({'action_type':'bad'})[3]['invalid']); self.assertEqual(e.step(dict(action_type='tool',tool_name='calculator',input=e.current_subtask()['input']))[3]['reason'],'budget')
    def test_control(self):
        e=self.env(); e.reset(); self.assertIn('hint',e.step({'action_type':'clarify'})[3]); self.assertIn('hint',e.step({'action_type':'delegate'})[3]); self.assertFalse(e.step({'action_type':'stop'})[3]['task_success'])
    def test_seed_split(self):
        self.assertEqual(TaskGenerator(3).generate(),TaskGenerator(3).generate()); g=TaskGenerator(3); self.assertNotEqual(g.generate('calculation')['subtasks'],g.generate('calculation','test')['subtasks'])
    def test_safe_calculator(self):
        e=self.env(); self.assertFalse(e.tools['calculator'].execute({'expression':'__import__("os")'})['success'])
    def test_limit(self):
        e=self.env(max_steps=1); e.reset(); self.assertTrue(e.step({'action_type':'bad'})[2])
    def test_action_schema(self):
        from shared.schemas import Action
        self.assertEqual(Action.__required_keys__, frozenset({'action_type'}))
        self.assertEqual(Action.__optional_keys__, frozenset({'tool_name', 'input'}))
    def test_result_schema(self):
        from shared.schemas import ToolResult
        e=self.env()
        for name, data in [('calculator', {'expression':'2*3'}), ('retriever', {'query':'capital of Egypt'}), ('web_search', {'query':'demo weather'}), ('database', {'operation':'get','key':'A'})]:
            result=e.tools[name].execute(data)
            self.assertEqual(set(result), set(ToolResult.__required_keys__))
            self.assertIsInstance(result['incomplete'], bool)
            self.assertTrue(result['success'])
            self.assertFalse(result['incomplete'])
if __name__=='__main__': unittest.main()
