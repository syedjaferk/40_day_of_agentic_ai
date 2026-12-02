from langchain_core.messages import HumanMessage

from common import TOOLS, llm

llm_with_tools = llm.bind_tools(TOOLS)

for q in [
    "What's the train fare from Chennai to Coimbatore?",
    "What is 1250 * 3 + 499?",
    "Hotel cost per night in Rameswaram?",
    "Who won the 2011 Cricket World Cup?",  # no tool fits -> should answer directly
]:
    ai = llm_with_tools.invoke([HumanMessage(q)])
    print(f"\nQ: {q}")
    print("  reasoning :", ai.additional_kwargs.get("reasoning_content", "(not returned)")[:200])
    print("  tool_calls:", [(c["name"], c["args"]) for c in ai.tool_calls] or "none -> answers directly")
