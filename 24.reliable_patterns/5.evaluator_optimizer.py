"""PATTERN 5: evaluator and optimizer as a LangGraph state machine. Write, score, and repeat until good enough or out of rounds."""
from typing import TypedDict

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

load_dotenv()
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

GOOD_ENOUGH = 8     # stop when the score reaches this
MAX_ROUNDS = 3      # or when we have tried this many times


class Verdict(BaseModel):
    score: int = Field(ge=1, le=10, description="1 = poor, 10 = excellent")
    feedback: str = Field(description="the single most important improvement, one sentence")


class State(TypedDict):
    topic: str
    draft: str
    score: int
    feedback: str
    round: int


judge = llm.with_structured_output(Verdict)


def generate(state):
    note = ""
    if state["draft"]:
        note = f"\nImprove it using this feedback: {state['feedback']}\nPrevious draft: {state['draft']}"
    draft = llm.invoke(f"Write a 2-sentence tagline for: {state['topic']}.{note}").content
    return {"draft": draft, "round": state["round"] + 1}


def evaluate(state):
    verdict = judge.invoke(f"Rate this tagline for '{state['topic']}' from 1 to 10 (clear, specific, memorable).\nTagline: {state['draft']}")
    print(f"round {state['round']}: score {verdict.score}/10 | {state['draft'][:60]!r}")
    return {"score": verdict.score, "feedback": verdict.feedback}


def decide(state):
    """The only place that chooses the next step, and it is plain code."""
    if state["score"] >= GOOD_ENOUGH or state["round"] >= MAX_ROUNDS:
        return "done"
    return "again"


graph = StateGraph(State)
graph.add_node("generate", generate)
graph.add_node("evaluate", evaluate)
graph.add_edge(START, "generate")
graph.add_edge("generate", "evaluate")
graph.add_conditional_edges("evaluate", decide, {"again": "generate", "done": END})
app = graph.compile()

if __name__ == "__main__":
    start = {"topic": "a Docker and Kubernetes course for beginners", "draft": "", "score": 0, "feedback": "", "round": 0}
    final = app.invoke(start)
    print("\nFINAL :", final["draft"])
    print("SCORE :", final["score"], "after", final["round"], "round(s)")
    print("\nGRAPH (Mermaid text, paste it into any Mermaid viewer):")
    print(app.get_graph().draw_mermaid())
