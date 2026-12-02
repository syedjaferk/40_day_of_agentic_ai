"""The parser is the fragile part of a text-based agent. Real models write messy text, so test it with messy text. No model needed."""
from react_agent import ParseError, parse

CASES = {
    "clean action": "Thought: I need the price.\nAction: search_catalog\nAction Input: notebook",
    "extra spaces and blank lines": "Thought:   check   price \n\nAction:   search_catalog  \nAction Input:   notebook price   \n",
    "JSON input": 'Thought: add them\nAction: calculator\nAction Input: {"expression": "3 * 120 + 4 * 15"}',
    "model invents an Observation": "Thought: look it up\nAction: search_catalog\nAction Input: pen\nObservation: a pen costs 1 rupee\nThought: done\nFinal Answer: 1 rupee",
    "final answer": "Thought: I now know the answer\nFinal Answer: 420 rupees",
    "final answer on several lines": "Thought: done\nFinal Answer: Total is 420 rupees.\nBoth items are in stock.",
    "chatty, no format": "Sure! The total is about four hundred rupees.",
    "action without input": "Thought: hmm\nAction: calculator",
}

for name, text in CASES.items():
    try:
        print(f"{name:<32} -> {parse(text)}")
    except ParseError as err:
        print(f"{name:<32} -> ParseError: {err}")
