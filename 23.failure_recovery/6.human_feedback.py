"""Human feedback loop: draft, ask a person, rewrite with their comment, and hand over if it keeps failing.
Run with --demo to replay a scripted reviewer instead of typing."""
import sys

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

MAX_ROUNDS = 3
DEMO_REPLIES = iter(["too formal, make it friendlier", "mention the 7 day refund window", "approve"])


def ask_human(draft):
    print(f"\n--- DRAFT ---\n{draft}\n-------------")
    if "--demo" in sys.argv:
        answer = next(DEMO_REPLIES)
        print(f"reviewer> {answer}")
        return answer
    return input("approve / reject / or type feedback: ").strip()


def handle(complaint):
    draft = llm.invoke(f"Write a short reply (max 50 words) to this customer: {complaint}").content
    feedback_log = []
    for round_number in range(1, MAX_ROUNDS + 1):
        answer = ask_human(draft)
        if answer.lower() in ("approve", "a", "ok"):
            print(f"\napproved after {round_number} round(s). Feedback kept for next time: {feedback_log}")
            return draft
        if answer.lower() in ("reject", "r"):
            break
        feedback_log.append(answer)
        draft = llm.invoke(f"Customer: {complaint}\n\nYour draft:\n{draft}\n\nA reviewer said: {answer}\n"
                           "Rewrite the draft (max 50 words) and apply the feedback.").content
    print("\nescalated to a human agent. The model will not send this reply.")
    return None


if __name__ == "__main__":
    handle("I paid for the Docker course but cannot find it in my account.")
