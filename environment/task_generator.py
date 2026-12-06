"""Generate reproducible tasks; test calculations use disjoint operands."""
import random
from shared.constants import TASK_CATEGORIES
class TaskGenerator:
    def __init__(self,seed=None): self.rng=random.Random(seed); self.counter=0
    def generate(self,category=None,split='train'):
        if split not in ('train','test'): raise ValueError('Unknown split')
        category=category or self.rng.choice(TASK_CATEGORIES)
        if category not in TASK_CATEGORIES: raise ValueError('Unknown category')
        self.counter+=1
        a=self.rng.randint(2,20) if split=='train' else self.rng.randint(21,40)
        b=self.rng.randint(2,9)
        calc=dict(tool_name='calculator',input={'expression':f'{a} * {b}'},expected=a*b)
        q,answer=self.rng.choice([('capital of Egypt','Cairo'),('largest planet','Jupiter')] if split=='train' else [('water formula','H2O')])
        retrieval=dict(tool_name='retriever',input={'query':q},expected=answer)
        web=dict(tool_name='web_search',input={'query':'demo weather' if split=='train' else 'demo exchange rate'},expected='Sunny' if split=='train' else 50)
        db=dict(tool_name='database',input={'operation':'get','key':'A' if split=='train' else 'C'},expected=12 if split=='train' else 8)
        steps={'calculation':[calc],'information_retrieval':[self.rng.choice([retrieval,web])],'structured_query':[db],'multi_step':[db,calc,retrieval] if split=='train' else [web,db,calc]}[category]
        return dict(task_id=self.counter,task_category=category,subtasks=steps,split=split)
