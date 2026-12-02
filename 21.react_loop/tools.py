"""Tools for the ReAct examples."""

import re

from react_agent import Tool

CATALOG = {
    "notebook": "A notebook costs 120 rupees. 40 are in stock.",
    "pen": "A pen costs 15 rupees. 200 are in stock.",
    "bag": "A bag costs 850 rupees. 5 are in stock.",
    "lamp": "A lamp costs 640 rupees. It is out of stock.",
}


def calculator(expression: str) -> str:
    if not re.fullmatch(r"[0-9+\-*/(). ]+", expression):
        raise ValueError("only digits and + - * / ( ) are allowed")
    return str(eval(expression, {"__builtins__": {}}))


def search_catalog(query: str) -> str:
    words = set(re.findall(r"[a-z]+", query.lower()))
    hits = [
        f"[{key}] {text}"
        for key, text in CATALOG.items()
        if words & set(re.findall(r"[a-z]+", (key + " " + text).lower()))
    ]
    return "\n".join(hits[:2]) or "no matching catalog entry"


TOOLS = [
    Tool(
        "calculator",
        "Evaluate arithmetic such as '3 * 120 + 4 * 15'. Input: the expression.",
        calculator,
    ),
    Tool(
        "search_catalog",
        "Look up the price and stock of a shop item (notebook, pen, bag, lamp). Input: the item name.",
        search_catalog,
    ),
]
