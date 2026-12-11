"""Калькулятор: «сколько будет 25 умножить на 4» без единого токена."""
from __future__ import annotations

import ast
import math
import operator
import re

_SPOKEN = [
    (r"\bумножить на\b|\bумноженное на\b|\bпомножить на\b|\bраз(?:а)? по\b|×|\bх\b|\bx\b", "*"),
    (r"\bразделить на\b|\bделить на\b|\bподелить на\b|\bделённое на\b|\bделенное на\b|÷|:", "/"),
    (r"\bплюс\b|\bприбавить\b|\bсложить с\b", "+"),
    (r"\bминус\b|\bотнять\b|\bвычесть\b", "-"),
    (r"\bв квадрате\b", "**2"),
    (r"\bв кубе\b", "**3"),
    (r"\bв степени\b", "**"),
    (r"\bкорень из\b|\bквадратный корень из\b", "sqrt "),
    (r"\bпроцентов от\b|\b% от\b", "/100*"),
]
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Mod: operator.mod,
}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("слишком большая степень")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sqrt" and len(node.args) == 1:
        return math.sqrt(_eval(node.args[0]))
    raise ValueError("недопустимое выражение")


def spoken_to_expr(text: str) -> str | None:
    t = text.replace(",", ".")
    for pattern, repl in _SPOKEN:
        t = re.sub(pattern, f" {repl} ", t)
    t = re.sub(r"sqrt\s+(\d+(?:\.\d+)?)", r"sqrt(\1)", t)
    expr = "".join(re.findall(r"sqrt\(|[\d.]+|\*\*|[-+*/()%]", t))
    if not re.search(r"\d", expr) or not re.search(r"[-+*/]|sqrt", expr):
        return None
    return expr


def leftover_words(text: str) -> list[str]:
    """Слова, которые не являются числами или операциями: если они есть — это не арифметика."""
    t = text
    for pattern, _ in _SPOKEN:
        t = re.sub(pattern, " ", t)
    return [w for w in re.findall(r"[^\W\d_]+", t) if w not in ("sqrt", "будет", "равно", "сколько")]


def evaluate(expr: str) -> float:
    return _eval(ast.parse(expr, mode="eval"))


def fmt(value: float) -> str:
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, float):
        value = round(value, 4)
    return str(value).replace(".", ",")
