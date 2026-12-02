from common import QUESTION, TOOLS, llm, parse_json
from langchain_core.messages import HumanMessage, SystemMessage
from react_agent import react_agent

MAX_STEPS = 100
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

#  "I'm going from Chennai to Madurai for 2 nights with 3 friends (4 people total). "
# "What's the total trip cost (train both ways + hotel)? Then give the cost per person."
def plan_and_execute(goal: str) -> str:
    plan = make_plan(goal)
    results = []
    print("Plan \n")
    print(plan)
    input("Press enter to execute")
    for itr, step in enumerate(plan):
        if step["tool"] == "final_answer":
            break
        context = "\n".join(f"Step {r['id']} result: {r['result']}" for r in results)
        print("$" * 30, "\n\n")
        print(f"Step {itr}, {step}")
        print("#" * 30)
        task = f"Overall goal: {goal}\nResults so far:\n{context or 'none'}\n\nDo ONLY this step: {step['task']}"
        result = react_agent(task, max_steps=MAX_STEPS, verbose=False)
        print(f"Step {step['id']} [{step['tool']}]: {result}")
        results.append({"id": step["id"], "result": result})
        print(f"Run {itr}: {results}")
        input("Press Enter to Proceed")

    summary = "\n".join(f"Step {r['id']}: {r['result']}" for r in results)
    return llm.invoke(
        f"Goal: {goal}\nStep results:\n{summary}\n\nWrite the final answer briefly."
    ).content


if __name__ == "__main__":
    print("\nFINAL:", plan_and_execute(QUESTION))
