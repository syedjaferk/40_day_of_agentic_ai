from common import QUESTION, llm
from demo2_planning import make_plan
from react_agent import react_agent


def plan_and_execute(goal: str) -> str:
    plan = make_plan(goal)
    results = []

    for step in plan:
        if step["tool"] == "final_answer":
            break
        context = "\n".join(f"Step {r['id']} result: {r['result']}" for r in results)
        task = f"Overall goal: {goal}\nResults so far:\n{context or 'none'}\n\nDo ONLY this step: {step['task']}"
        result = react_agent(task, max_steps=3, verbose=False)
        print(f"Step {step['id']} [{step['tool']}]: {result}")
        results.append({"id": step["id"], "result": result})

    summary = "\n".join(f"Step {r['id']}: {r['result']}" for r in results)
    return llm.invoke(f"Goal: {goal}\nStep results:\n{summary}\n\nWrite the final answer briefly.").content


if __name__ == "__main__":
    print("\nFINAL:", plan_and_execute(QUESTION))
