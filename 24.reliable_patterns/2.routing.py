"""PATTERN 2: routing. One small classification step, then a specialist for each kind of request."""
from typing import Literal

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

load_dotenv()
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)


class Route(BaseModel):
    kind: Literal["refund", "technical", "general"]
    confidence: float = Field(ge=0, le=1, description="how sure you are, from 0 to 1")


SPECIALISTS = {
    "refund": "You handle refunds. Policy: 7 days, money back in 5 working days. Reply in 2 sentences.",
    "technical": "You are a support engineer. Ask for the exact error and the browser. Reply in 2 sentences.",
    "general": "You answer general academy questions politely in 2 sentences.",
}
router = llm.with_structured_output(Route)


def handle(message):
    route = router.invoke(f"Classify this customer message as refund, technical or general, with a confidence from 0 to 1:\n{message}")
    print(f"  routed to: {route.kind} (confidence {route.confidence})")
    if route.confidence < 0.6:                       # not sure: do not guess, hand over to a person
        return "[sent to a human: the request was unclear]"
    return llm.invoke(f"{SPECIALISTS[route.kind]}\n\nCustomer: {message}").content


if __name__ == "__main__":
    messages = [
        "I want my money back for the Java course",
        "The video player shows a black screen on Firefox",
        "hmm",
        "When does the next batch start?",
    ]
    for message in messages:
        print("\nMESSAGE:", message)
        print("REPLY  :", handle(message))
