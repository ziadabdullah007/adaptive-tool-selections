import ast, operator
from .base_tool import BaseTool
class Calculator(BaseTool):
    name='calculator'
    def compute(self, data):
        expression=data['expression']
        if len(expression)>200: raise ValueError('Expression too long')
        ops={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}
        def evaluate(node):
            if isinstance(node,ast.Constant) and type(node.value) in (int,float): return node.value
            if isinstance(node,ast.BinOp) and type(node.op) in ops: return ops[type(node.op)](evaluate(node.left),evaluate(node.right))
            if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)): return evaluate(node.operand)*(-1 if isinstance(node.op,ast.USub) else 1)
            raise ValueError('Unsupported expression')
        return evaluate(ast.parse(expression,mode='eval').body)
