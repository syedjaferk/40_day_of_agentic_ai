"""A minimal ReAct agent loop with guardrails, built by hand (no framework magic)."""

from common import TOOLS, llm
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

REACT_SYSTEM = """You are a careful assistant that solves tasks using tools.
- Use tools for every fact and every calculation. Never guess numbers.
- Call one tool at a time and read its result before deciding the next step.
- If a tool returns ERROR, fix your input or choose a different approach.
- When you have everything, reply with the final answer and no tool call."""


def react_agent(
    task: str, tools=TOOLS, max_steps: int = 8, verbose: bool = True
) -> str:
    tool_map = {t.name: t for t in tools}
    llm_with_tools = llm.bind_tools(tools)
    messages = [SystemMessage(REACT_SYSTEM), HumanMessage(task)]
    seen_calls = set()

    for step in range(1, max_steps + 1):
        ai = llm_with_tools.invoke(messages)
        messages.append(ai)

        if verbose:
            reasoning = ai.additional_kwargs.get("reasoning_content", "")
            if reasoning:
                print(f"\n[step {step}] THOUGHT: {reasoning.strip()[:300]}")

        # No tool call => the model thinks it's done
        if not ai.tool_calls:
            return ai.content

        for call in ai.tool_calls:
            name, args = call["name"], call["args"]
            signature = (name, str(sorted(args.items())))

            if name not in tool_map:  # hallucinated tool
                result = f"ERROR: unknown tool '{name}'. Available: {list(tool_map)}"
            elif signature in seen_calls:  # loop guard
                result = (
                    "ERROR: you already made this exact call. Use the earlier result."
                )
            else:
                seen_calls.add(signature)
                try:
                    result = tool_map[name].invoke(args)
                except Exception as e:  # noqa: BLE001
                    result = f"ERROR: {e}"

            if verbose:
                print(
                    f"[step {step}] ACTION: {name}({args})  ->  OBSERVATION: {result}"
                )
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    return "STOPPED: reached max_steps without a final answer."


if __name__ == "__main__":
    from common import QUESTION

    print("\nFINAL:", react_agent(QUESTION))
