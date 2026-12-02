from common import QUESTION, TOOLS, llm, parse_json
from langchain_core.messages import HumanMessage, SystemMessage

MAX_STEPS = 6
TOOL_LIST = "\n".join(f"- {t.name}: {t.description}" for t in TOOLS)
print("tool list ", TOOL_LIST)

PLANNER_PROMPT = f"""You are a planner for an AI agent.
Break the user's goal into 2-{MAX_STEPS} small, ordered steps.
Each step must use exactly ONE of these tools, or "final_answer" for the last step:
{TOOL_LIST}

Rules:
- Put lookups before calculations.
- Do not invent tools. Do not do the maths yourself.
- Return ONLY JSON in this shape:
{{"steps": [{{"id": 1, "task": "...", "tool": "..."}}]}}"""


def make_plan(goal: str) -> list[dict]:
    reply = llm.invoke([SystemMessage(PLANNER_PROMPT), HumanMessage(goal)])
    steps = parse_json(reply.content)["steps"]

    # Validate the plan before trusting it
    allowed = {t.name for t in TOOLS} | {"final_answer"}
    for s in steps:
        if s["tool"] not in allowed:
            raise ValueError(f"Plan uses unknown tool: {s['tool']}")
    if len(steps) > MAX_STEPS:
        raise ValueError("Over-planned: too many steps")
    return steps


if __name__ == "__main__":
    for step in make_plan(QUESTION):
        print(f"{step['id']}. [{step['tool']}] {step['task']}")
