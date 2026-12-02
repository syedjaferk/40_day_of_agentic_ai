"""Plan -> Execute (ReAct) -> Reflect -> Replan, with a budget guard."""

from common import QUESTION, TOOLS, llm, parse_json
from langchain_core.messages import HumanMessage, SystemMessage
from react_agent import react_agent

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


CRITIC_PROMPT = """You are a strict reviewer. Check the ANSWER against the GOAL using the TRACE.
Checklist:
1. Does it answer every part of the goal?
2. Is every number traceable to a tool result in the TRACE?
3. Is the arithmetic consistent?
Return ONLY JSON: {"ok": true|false, "issues": ["..."]}"""


class Budget:
    """Stops runaway costs: caps LLM-heavy stages and replans."""

    def __init__(self, max_replans: int = 1, max_steps_total: int = 15):
        self.max_replans = max_replans
        self.max_steps_total = max_steps_total
        self.steps_used = 0

    def spend(self, n: int = 1):
        self.steps_used += n
        if self.steps_used > self.max_steps_total:
            raise RuntimeError(f"Budget exceeded: {self.steps_used} steps")


def execute(goal: str, plan: list[dict], budget: Budget) -> tuple[str, str]:
    trace = []
    for step in plan:
        if step["tool"] == "final_answer":
            break
        budget.spend()
        ctx = "\n".join(trace) or "none"
        out = react_agent(
            f"Goal: {goal}\nResults so far:\n{ctx}\n\nDo ONLY this step: {step['task']}",
            max_steps=MAX_STEPS,
            verbose=False,
        )
        trace.append(f"Step {step['id']} ({step['tool']}): {out}")
    trace_text = "\n".join(trace)
    budget.spend()
    answer = llm.invoke(
        f"Goal: {goal}\nTrace:\n{trace_text}\n\nGive the final answer briefly."
    ).content
    return answer, trace_text


def critique(goal: str, answer: str, trace: str) -> dict:
    reply = llm.invoke(
        [
            SystemMessage(CRITIC_PROMPT),
            HumanMessage(f"GOAL:\n{goal}\n\nTRACE:\n{trace}\n\nANSWER:\n{answer}"),
        ]
    )
    try:
        return parse_json(reply.content)
    except Exception:  # noqa: BLE001  - a broken critic shouldn't crash the agent
        return {"ok": True, "issues": ["critic output unparseable; accepted answer"]}


def run(goal: str) -> str:
    budget = Budget()
    feedback = ""
    for attempt in range(budget.max_replans + 1):
        plan = make_plan(
            goal
            + (
                f"\n\nA previous attempt had these issues, fix them:\n{feedback}"
                if feedback
                else ""
            )
        )
        print(f"\n=== Attempt {attempt + 1}: plan ===")
        for s in plan:
            print(f"  {s['id']}. [{s['tool']}] {s['task']}")

        answer, trace = execute(goal, plan, budget)
        verdict = critique(goal, answer, trace)
        print("Critic:", verdict)

        if verdict.get("ok"):
            return answer
        feedback = "\n".join(verdict.get("issues", []))

    return answer + "\n\n(Note: reviewer still had concerns: " + feedback + ")"


if __name__ == "__main__":
    print("\nFINAL ANSWER:\n", run(QUESTION))
