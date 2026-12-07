"""PATTERN 3: parallel work.
(a) Sectioning: independent checks run at the same time.
(b) Voting: ask the same question several times and take the majority."""
import asyncio
import time
from collections import Counter

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

REPLY = "Sure, I have refunded 6999 rupees to your card. It will arrive in 5 working days."


async def check(name, question):
    answer = await llm.ainvoke(f"{question}\n\nReply:\n{REPLY}\n\nAnswer with exactly PASS or FAIL.")
    return name, answer.content.strip().upper()


async def sectioning():
    started = time.perf_counter()
    results = await asyncio.gather(              # three independent checks, all at the same time
        check("tone", "Is this reply polite and friendly?"),
        check("policy", "Does it follow the policy 'refund within 7 days, money back in 5 working days'?"),
        check("pii", "Is it free of personal data such as card numbers or addresses?"),
    )
    print("sectioning:", dict(results), f"({time.perf_counter() - started:.2f}s)")
    return all(answer == "PASS" for _, answer in results)


async def voting(n=5):
    question = "Is this sentence a complaint, a question or praise? One word.\nSentence: 'Where can I download my certificate?'"
    votes = []
    for _ in range(n):
        answer = await llm.ainvoke(question)
        votes.append(answer.content.strip().lower())
    winner, count = Counter(votes).most_common(1)[0]
    print(f"voting   : {dict(Counter(votes))} -> {winner} ({count}/{n})")
    return winner if count / n >= 0.6 else "no clear majority: escalate"


async def main():
    print("all checks pass:", await sectioning())
    print("final label:", await voting())


asyncio.run(main())
