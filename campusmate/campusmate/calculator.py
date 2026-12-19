"""A safe calculator: it walks the syntax tree and never uses eval()."""
import ast
import operator
import re

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def _walk(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_walk(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _walk(node.left), _walk(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e6):
            raise ValueError("That power is too large.")
        return _OPS[type(node.op)](left, right)
    raise ValueError("Only numbers and + - * / % ** ( ) are allowed.")


def evaluate(expression):
    if len(expression) > 100:
        raise ValueError("That sum is too long.")
    try:
        return _walk(ast.parse(expression, mode="eval").body)
    except (SyntaxError, ZeroDivisionError, OverflowError) as error:
        raise ValueError(f"I could not work that out: {error}") from error


def to_expression(text):
    """Turn "what is 18 percent of 250" into "18/100*250"."""
    s = text.lower().replace(",", "")
    s = re.sub(r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s*of\s*", r"\1/100*", s)
    for words, symbol in (("to the power of", "**"), ("to the power", "**"), ("multiplied by", "*"),
                          ("divided by", "/"), ("times", "*"), ("plus", "+"), ("minus", "-"), ("^", "**")):
        s = s.replace(words, symbol)
    s = re.sub(r"(?<=\d)\s*x\s*(?=\d)", "*", s)
    pieces = re.findall(r"[\d.+\-*/%() ]+", s)
    pieces = [p.strip() for p in pieces if re.search(r"\d\s*\)?\s*[+\-*/%]", p)]
    if not pieces:
        raise ValueError("Please write the sum with numbers and symbols, for example 45 * 12.")
    return max(pieces, key=len)
