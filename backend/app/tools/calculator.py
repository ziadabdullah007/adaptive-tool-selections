
import ast
import operator
import time


OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def calculate(expression: str):
    started = time.perf_counter()

    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Expression cannot be empty")

    if len(expression) > 200:
        raise ValueError("Expression is too long")

    tree = ast.parse(expression, mode="eval")

    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)

        if (
            isinstance(node, ast.Constant)
            and type(node.value) in (int, float)
        ):
            return node.value

        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            left = visit(node.left)
            right = visit(node.right)

            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent is too large")

            result = OPS[type(node.op)](left, right)

            if isinstance(result, complex):
                raise ValueError("Complex results are not supported")

            if abs(result) > 1e100:
                raise ValueError("Result is too large")

            return result

        if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
            return OPS[type(node.op)](visit(node.operand))

        raise ValueError("Only basic arithmetic expressions are allowed")

    value = visit(tree)

    return {
        "tool": "calculator",
        "success": True,
        "output": value,
        "execution_time": time.perf_counter() - started,
        "execution_cost": 0.0,
    }
