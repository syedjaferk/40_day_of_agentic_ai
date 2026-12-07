"""PATTERN 1: a prompt chain with gates. Fixed steps. A model call in some steps, plain code checks (gates) between them."""
import re

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel

load_dotenv()
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

ORDERS = {
    "8812": {"item": "Docker course", "paid": 6999, "days_ago": 3},
    "7001": {"item": "Agentic AI course", "paid": 4999, "days_ago": 20},
}


class Extract(BaseModel):
    order_id: str
    wants: str          # "refund" or "other"


def handle(email):
    # step 1 (model): read the facts from the email
    facts = llm.with_structured_output(Extract).invoke(
        f"Extract the order id (digits only) and what the customer wants (refund or other):\n{email}")
    print(f"step 1  extracted: {facts}")

    # gate 1 (code): is the order real?
    if not re.fullmatch(r"\d{4}", facts.order_id) or facts.order_id not in ORDERS:
        print("GATE 1  failed: unknown order id -> ask the customer")
        return "I could not find that order. Could you send the 4-digit order number from your receipt?"
    order = ORDERS[facts.order_id]

    # gate 2 (code): the refund rule is NOT the model's decision
    if facts.wants == "refund" and order["days_ago"] > 7:
        print(f"GATE 2  failed: bought {order['days_ago']} days ago, the window is 7 -> polite refusal, no model needed")
        return f"Sorry, refunds are only possible within 7 days. Your {order['item']} was bought {order['days_ago']} days ago."

    # step 2 (model): write the reply from verified facts only
    reply = llm.invoke(f"Write a 2-sentence friendly reply approving a refund of {order['paid']} rupees "
                       f"for the {order['item']}. Mention the 5 working days.").content
    print("step 2  drafted reply")

    # gate 3 (code): check the draft before sending
    if str(order["paid"]) not in reply:
        print("GATE 3  failed: the amount is missing from the draft")
        return "ESCALATE"
    print("GATE 3  passed")
    return reply


if __name__ == "__main__":
    emails = [
        "Hi, please refund order 8812, the video quality is poor.",
        "Refund order 7001 please.",
        "Please refund my order, I lost the number.",
    ]
    for email in emails:
        print("\nEMAIL :", email)
        print("REPLY :", handle(email))
