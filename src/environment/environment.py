"""Custom environment with bounded episodes and injectable reward."""
import random
from copy import deepcopy
from shared.constants import ACTION_TYPES
from .task_generator import TaskGenerator
from .tools.calculator import Calculator
from .tools.retriever import Retriever
from .tools.web_search import WebSearch
from .tools.database import Database
class Environment:
    def __init__(self,seed=None,tool_config=None,budget=10.,max_steps=20,max_retries=2,reward_fn=None):
        self.rng=random.Random(seed); self.generator=TaskGenerator(seed)
        self.tools={cls.name:cls((tool_config or {}).get(cls.name),self.rng) for cls in (Calculator,Retriever,WebSearch,Database)}
        self.budget=budget; self.max_steps=max_steps; self.max_retries=max_retries; self.reward_fn=reward_fn or self.default_reward
        self.done=True
    def reset(self,task=None,category=None,split='train'):
        self.task=deepcopy(task or self.generator.generate(category,split)); self.index=0; self.calls=0; self.retries=0; self.last=None; self.done=False
        self.state=dict(task_id=self.task['task_id'],task_category=self.task['task_category'],task_progress=0.,available_tools=list(self.tools),previous_outcomes=[],remaining_budget=float(self.budget),uncertainty=1.)
        return deepcopy(self.state)
    def current_subtask(self):
        if self.index>=len(self.task['subtasks']): return None
        s=self.task['subtasks'][self.index]; return {'input':deepcopy(s['input'])}
    @staticmethod
    def default_reward(info):
        return (2 if info['correct'] else 0)+(5 if info['task_success'] else 0)-info['execution_cost']-.1*info['execution_time']-(1 if info['invalid'] or info['reason'] in ('failed','incomplete','incorrect','premature_stop') else .05)
    def step(self,action):
        if self.done: raise RuntimeError('Reset before stepping')
        self.calls+=1; sub=self.task['subtasks'][self.index] if self.index<len(self.task['subtasks']) else None
        info=dict(result=None,correct=False,complete=False,invalid=False,reason='',execution_cost=0.,execution_time=0.,task_success=False,expected_tool=sub['tool_name'] if sub else None)
        kind=action.get('action_type') if isinstance(action,dict) else None
        if kind=='stop':
            self.done=True; info['task_success']=sub is None; info['reason']='completed' if sub is None else 'premature_stop'
        elif kind in ('clarify','delegate') and sub:
            info.update(reason=kind,execution_cost=.1,execution_time=.2)
            if self.state['remaining_budget']<.1: info.update(invalid=True,reason='budget',execution_cost=0.,execution_time=0.)
            else:
                info['hint']=self.current_subtask(); self.state['uncertainty']*=.8
        elif kind in ('tool','retry') and sub:
            if kind=='retry':
                if self.last is None or self.retries>=self.max_retries: action={}
                else: action=self.last; self.retries+=1
            name=action.get('tool_name'); tool=self.tools.get(name) if isinstance(name,str) else None
            if tool is None or name not in self.state['available_tools'] or not isinstance(action.get('input'),dict): info.update(invalid=True,reason='invalid_tool_or_retry')
            elif tool.config['cost']>self.state['remaining_budget']: info.update(invalid=True,reason='budget')
            else:
                result=tool.execute(action['input']); info.update(result=result,execution_cost=result['execution_cost'],execution_time=result['execution_time'])
                correct=result['success'] and not result['incomplete'] and result['output']==sub['expected'] and action['input']==sub['input']
                info['correct']=bool(correct); info['reason']='correct' if correct else 'incomplete' if result['incomplete'] else 'failed' if not result['success'] else 'incorrect'
                if correct:
                    self.index+=1; self.last=None; self.retries=0
                    self.state['uncertainty']=1-result['confidence']
                else: self.last=deepcopy(action); self.state['uncertainty']=min(1.,self.state['uncertainty']+.1)
        else: info.update(invalid=True,reason='invalid_action')
        self.state['remaining_budget']=max(0.,self.state['remaining_budget']-info['execution_cost'])
        self.state['task_progress']=self.index/len(self.task['subtasks']); info['complete']=self.state['task_progress']==1
        if self.calls>=self.max_steps or (self.state['remaining_budget']<=0 and not info['complete']): self.done=True; info['task_success']=info['complete']; info['terminated_by_limit']=True
        self.state['previous_outcomes'].append(deepcopy(info))
        return deepcopy(self.state),float(self.reward_fn(info)),self.done,deepcopy(info)
