"""Run the hand-written ReAct agent against a real model."""

from model import llm
from react_agent import ReActAgent
from tools import TOOLS

agent = ReActAgent(llm, TOOLS, max_steps=10)
result = agent.run(
    "If I buy 3 notebooks and 4 pens, what do I pay in total, and are there enough of each in stock?"
)

print("\nANSWER :", result.answer)
print("STOPPED:", result.stopped_because, "after", len(result.steps), "tool calls")
