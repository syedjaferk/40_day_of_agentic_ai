"""PATTERN 4: orchestrator and workers. A model plans the subtasks, workers do them side by side, a last call joins the results."""
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

load_dotenv()
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)


class Subtasks(BaseModel):
    tasks: list[str] = Field(max_length=4, description="independent subtasks, one sentence each")


def worker(task):
    return llm.invoke(f"Do this subtask in at most 2 sentences:\n{task}").content


def solve(goal):
    # the orchestrator: decide the subtasks at run time (at most 4)
    plan = llm.with_structured_output(Subtasks).invoke(f"Split this goal into at most 4 independent subtasks:\n{goal}")
    print("orchestrator plan:")
    for number, task in enumerate(plan.tasks, start=1):
        print(f"  {number}. {task}")

    # the workers: run side by side
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(worker, plan.tasks))
    for task, result in zip(plan.tasks, results):
        print(f"worker  | {task[:38]:<38} -> {result[:60]}")

    # the last step: join everything into one answer
    notes = "\n".join(f"- {task}: {result}" for task, result in zip(plan.tasks, results))
    return llm.invoke(f"Goal: {goal}\nFindings:\n{notes}\nWrite a 3-sentence summary.").content


if __name__ == "__main__":
    print("\nSUMMARY:", solve("Prepare a one-page comparison of Docker Compose, Docker Swarm and Kubernetes for a small team."))
