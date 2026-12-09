"""The calculator's tools: real Python functions + the argument models the LLM sees.

The LLM never runs these functions. It only ASKS for them by name with arguments;
our code checks the arguments and runs the function.
"""
import ast
import math

from pydantic import BaseModel, Field

from common.tools import Tool, ToolRegistry


# --------------------------------------------------------------------------- 1. argument models
# Each model becomes the tool's JSON schema (what the LLM reads) AND validates its arguments.
class TwoNumbers(BaseModel):
    a: float = Field(description="First number")
    b: float = Field(description="Second number")


class Expression(BaseModel):
    expression: str = Field(description="Arithmetic expression, e.g. '(13*7+2)/4'. Numbers and + - * / // % ** only.")


# --------------------------------------------------------------------------- 2. the functions
def add(a: float, b: float) -> float:
    return a + b


def multiply(a: float, b: float) -> float:
    return a * b


MAX_EXPRESSION_CHARS = 200
MAX_RESULT_DIGITS = 4000  # refuse results like 9**9**9 that would freeze the program

_OPERATORS = {
    ast.Add: lambda x, y: x + y, ast.Sub: lambda x, y: x - y, ast.Mult: lambda x, y: x * y,
    ast.Div: lambda x, y: x / y, ast.FloorDiv: lambda x, y: x // y, ast.Mod: lambda x, y: x % y,
    ast.Pow: lambda x, y: x ** y,
}


def evaluate(expression: str) -> float:
    """Safely compute an arithmetic expression.

    NEVER use Python's eval() on text written by a model: it can run any code.
    Instead we parse the text into a tree and compute only numbers and operators.
    """
    if len(expression) > MAX_EXPRESSION_CHARS:
        raise ValueError(f"expression too long (max {MAX_EXPRESSION_CHARS} characters)")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        raise ValueError(f"not a valid expression: {expression!r}") from None
    try:
        value = _compute(tree.body)
    except ZeroDivisionError:
        raise ValueError("division by zero") from None
    except OverflowError:
        raise ValueError("result is too large") from None
    if isinstance(value, complex):
        raise ValueError("the result is not a real number")
    return float(value)


def _compute(node: ast.AST) -> float:
    # a plain number (True/False are technically ints in Python: reject them)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    # -x or +x
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _compute(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    # left <operator> right
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left, right = _compute(node.left), _compute(node.right)
        if isinstance(node.op, ast.Pow) and abs(left) > 1 and right > 0 \
                and right * math.log10(abs(left)) > MAX_RESULT_DIGITS:
            raise ValueError("result is too large")
        return _OPERATORS[type(node.op)](left, right)
    # anything else: names, function calls, attributes, strings ... is refused
    raise ValueError("only numbers and + - * / // % ** are allowed")


# --------------------------------------------------------------------------- 3. the registry
# The descriptions tell the model WHEN to use each tool. They matter as much as the code.
TOOLS = ToolRegistry([
    Tool("add", "Add exactly two numbers. Use for a single addition.", TwoNumbers, add),
    Tool("multiply", "Multiply exactly two numbers. Use for a single multiplication.", TwoNumbers, multiply),
    Tool("evaluate", "Evaluate an arithmetic expression. Use for anything with more than one operation.",
         Expression, evaluate),
])
