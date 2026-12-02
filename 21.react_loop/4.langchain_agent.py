"""The same job with LangChain's create_agent (native tool calling). Compare what you got for free with what you wrote by hand."""

from langchain.agents import create_agent
from langchain_core.tools import tool
from model import llm
from tools import calculator, search_catalog


@tool
def calc(expression: str) -> str:
    """Evaluate arithmetic such as '3 * 120 + 4 * 15'."""
    return calculator(expression)


@tool
def catalog(query: str) -> str:
    """Look up the price and stock of a shop item (notebook, pen, bag, lamp)."""
    return search_catalog(query)


agent = create_agent(
    llm,
    [calc, catalog],
    system_prompt="Answer using the tools. Never guess a fact or a number.",
)

question = "If I buy 3 notebooks and 4 pens, what do I pay in total, and are there enough of each in stock?"

# stream_mode="updates" yields one event per node, so you can watch the loop turn
for event in agent.stream(
    {"messages": [{"role": "user", "content": question}]},
    {"recursion_limit": 12},  # <- the max-steps guard
    stream_mode="updates",
):
    for node, update in event.items():
        msg = update["messages"][-1]
        if msg.type == "ai" and msg.tool_calls:
            print(
                f"[{node}] model asks for:",
                [(c["name"], c["args"]) for c in msg.tool_calls],
            )
        elif msg.type == "tool":
            print(f"[{node}] observation  :", msg.content[:100])
        else:
            print(f"[{node}] final answer :", msg.content)
