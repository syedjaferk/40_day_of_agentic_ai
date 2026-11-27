"""Shared LLM, tools and helpers for Session 27."""

import ast
import json
import operator
import re

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_groq import ChatGroq

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

# ---------- Mock data (stands in for real APIs) ----------
TRAIN_FARES = {  # one-way sleeper fare per person, INR
    ("chennai", "madurai"): 450,
    ("chennai", "coimbatore"): 520,
    ("madurai", "rameswaram"): 180,
}
HOTEL_PRICES = {  # per room per night, INR (a room fits 2 people)
    "madurai": 1800,
    "coimbatore": 2200,
    "rameswaram": 1500,
}


@tool
def get_train_fare(source: str, destination: str) -> str:
    """Return the one-way sleeper train fare in INR, per person, between two cities."""
    key = (source.lower().strip(), destination.lower().strip())
    fare = TRAIN_FARES.get(key) or TRAIN_FARES.get(key[::-1])
    if fare is None:
        return f"ERROR: no fare data for {source} -> {destination}"
    return str(fare)


@tool
def get_hotel_price(city: str) -> str:
    """Return the hotel price in INR per room per night for a city. One room fits 2 people."""
    price = HOTEL_PRICES.get(city.lower().strip())
    if price is None:
        return f"ERROR: no hotel data for {city}"
    return str(price)


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
}


def _safe_eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Only numbers and + - * / ( ) are allowed")


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression such as '2*450*4 + 2*1800*2'. Use this for ALL maths."""
    try:
        return str(_safe_eval(ast.parse(expression, mode="eval").body))
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {e}"


TOOLS = [get_train_fare, get_hotel_price, calculator]


def parse_json(text: str) -> dict:
    """Pull the first JSON object out of an LLM reply (handles ```json fences)."""
    text = re.sub(r"```(?:json)?", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"No JSON found in: {text[:200]}")
    return json.loads(text[start : end + 1])


QUESTION = (
    "I'm going from Chennai to Madurai for 2 nights with 3 friends (4 people total). "
    "What's the total trip cost (train both ways + hotel)? Then give the cost per person."
)
