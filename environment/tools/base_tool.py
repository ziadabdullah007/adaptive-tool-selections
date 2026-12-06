"""Common seeded simulation interface: execute(input_data) -> ToolResult."""
import random
from shared.config import TOOL_CONFIG
class BaseTool:
    name = ''
    def __init__(self, config=None, rng=None):
        self.config = {**TOOL_CONFIG[self.name], **(config or {})}
        if config and 'success_probability' in config and 'failure_probability' not in config:
            self.config['failure_probability'] = 1-self.config['success_probability']
        if config and 'failure_probability' in config and 'success_probability' not in config:
            self.config['success_probability'] = 1-self.config['failure_probability']
        c = self.config
        for k in ('success_probability','failure_probability','quality','incomplete_probability'):
            if not 0 <= c[k] <= 1: raise ValueError(k)
        if abs(c['success_probability']+c['failure_probability']-1)>1e-8 or min(c['cost'],c['delay'])<0: raise ValueError('Invalid configuration')
        self.rng = rng or random.Random()
    def compute(self, data):
        raise NotImplementedError
    def execute(self, input_data):
        c=self.config
        result=dict(tool_name=self.name, success=False, output=None, execution_time=c['delay'], execution_cost=c['cost'], confidence=0.0, incomplete=False)
        if self.rng.random() < c['failure_probability']: return result
        try: output=self.compute(input_data)
        except (ValueError, KeyError, TypeError, ArithmeticError, SyntaxError): return result
        if output is None: return result
        incomplete=self.rng.random()<c['incomplete_probability']
        result.update(success=True, output=None if incomplete else output, confidence=c['quality']*(.5 if incomplete else 1), incomplete=incomplete)
        return result
