# Session 24 · Reliable Agent Design Patterns

% Add the class video here once it is uploaded (same iframe block as the other sessions).

## The big idea

A smart model is not a reliable system. Reliability comes from **design**: where the model decides, where your **code** decides, and what protects each model call.
This session gives you six small, proven patterns. Each one answers a question you will meet again and again:

| Question | Pattern |
|---|---|
| The steps are always the same | **Prompt chain** with gates |
| Different requests need different handling | **Routing** |
| Independent checks, or I want more confidence | **Parallel work** (sectioning, voting) |
| I do not know the subtasks in advance | **Orchestrator and workers** |
| The answer gets better with repeats | **Evaluator and optimizer** (a state machine) |
| The model's actions can cause damage | **Safe tools** (idempotency, limits, approval) |

**Everyday example:** a hospital. You do not meet "one very smart doctor" who decides everything. A **triage nurse** sends you to the right place (routing). A **checklist** before surgery must be ticked in order (chain with gates).
**Two doctors** read the same scan (voting). A **lead surgeon** splits a big operation among a team (orchestrator and workers). The **pharmacy will not exceed a dose** whoever asks (hard limits in code). A **form** stops the same
operation from being done twice (idempotency). Clever people, working **inside a system that makes mistakes hard**.

```{raw} html
:file: ../diagrams/s24-choose.html
```

:::{note}
Every example below is one complete file. Copy it, save it, and run it. Example 6 needs no model, so its output is **real**. For the others, the control flow (gates, routes, parallel calls, graph steps) is real,
and the model's exact words are "typical output". Each model example starts with the same three setup lines (`load_dotenv`, `ChatGroq`, `llm`), so every file stands alone.
:::

## Six rules behind every pattern

1. **Use the simplest design that works.** One call first, then a chain, then a router, and only then an agent loop.
2. **Code decides what code can decide.** Policy ("refunds within 7 days"), arithmetic, limits and permissions belong in code. Code can be tested, and nobody can talk it out of a rule.
3. **Check at every border.** Check what goes **into** the model (is this order real?) and what comes **out** (does the draft contain the amount?).
4. **Keep the model's job small.** One clear task per call, a typed output, examples.
5. **Make failure cheap and visible.** Safe defaults, early exits, hand over to a person, logs.
6. **Fewer paths, more trust.** The fewer paths a system can take, the easier it is to test.

## Pattern 1 · Prompt chain with gates

Split the task into **fixed steps**. Some steps are model calls. Between the steps, a **gate** (plain code) checks the result and can stop the chain.

```{raw} html
:file: ../diagrams/s24-chain.html
```

**File: `1.prompt_chain.py`**

```python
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
```

**Output** for three emails (the reply wording is typical):

```text
EMAIL : Hi, please refund order 8812, the video quality is poor.
step 1  extracted: order_id='8812' wants='refund'
step 2  drafted reply
GATE 3  passed
REPLY : Of course! We have approved your refund of 6999 rupees for the Docker course. You will see it in your account within 5 working days.

EMAIL : Refund order 7001 please.
step 1  extracted: order_id='7001' wants='refund'
GATE 2  failed: bought 20 days ago, the window is 7 -> polite refusal, no model needed
REPLY : Sorry, refunds are only possible within 7 days. Your Agentic AI course was bought 20 days ago.

EMAIL : Please refund my order, I lost the number.
step 1  extracted: order_id='unknown' wants='refund'
GATE 1  failed: unknown order id -> ask the customer
REPLY : I could not find that order. Could you send the 4-digit order number from your receipt?
```

What this design gives you:

- **The refund rule cannot be argued with.** In the second email the model never wrote a reply, because code said no. A prompt that says "refunds within 7 days" can be beaten by a clever customer. An `if` cannot.
- **Two of the three emails used one model call, not two.**
- **The model only sees checked facts** (a real order, the real amount) when it writes the reply, so it cannot invent a price.
- **Every gate is a unit test.** You can test gates 1 and 2 with no model at all.

Use a chain when the steps are **always the same**. Its weakness: it cannot handle a case you did not plan for. The next patterns help there.

## Pattern 2 · Routing

If requests come in different kinds, one prompt that handles all of them gets long and confused. Instead, **route** first with a small classification step, then use a **specialist** for each kind.

```{raw} html
:file: ../diagrams/s24-routing.html
```

**File: `2.routing.py`**

```python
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
```

**Output:**

```text
MESSAGE: I want my money back for the Java course
  routed to: refund (confidence 0.96)
REPLY  : Sorry the Java course did not work out. Refunds are possible within 7 days and the money returns in 5 working days.

MESSAGE: The video player shows a black screen on Firefox
  routed to: technical (confidence 0.91)
REPLY  : Could you tell me the exact error message you see and your Firefox version? That will help us fix it quickly.

MESSAGE: hmm
  routed to: general (confidence 0.3)
REPLY  : [sent to a human: the request was unclear]

MESSAGE: When does the next batch start?
  routed to: general (confidence 0.88)
REPLY  : The next batch starts on the first Tuesday of next month, with live classes at 7 pm IST.
```

Key points:

- The route is a `Literal[...]`. The model **cannot** invent a fourth kind, and a fixed value is easy to act on.
- The **confidence** is an escape hatch. The message `"hmm"` has no clear meaning, so it went to a person instead of a guess.
- Routing saves money too: send easy requests to a **small cheap model** and hard ones to a strong model.
- Each specialist has its **own** short prompt and rules. You can improve the refund specialist without breaking the technical one.

Count how often each route is used and how often a person takes over. A sudden rise in "general" or "human" often means a new kind of request has appeared that deserves its own specialist.

## Pattern 3 · Parallel work: sectioning and voting

When parts of a task are **independent**, run them **at the same time**. There are two ways to use this.

```{raw} html
:file: ../diagrams/s24-parallel.html
```

- **Sectioning**: different checks at once. Three checks cost the time of the slowest one, and each check is a small focused prompt.
- **Voting**: ask the **same** question several times and take the majority. Models are not perfectly steady, so the majority is more reliable than one answer.

**File: `3.parallel.py`**

```python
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
```

**Output** (typical; the timing is that of a scripted model):

```text
sectioning: {'tone': 'PASS', 'policy': 'PASS', 'pii': 'PASS'} (0.01s)
all checks pass: True
voting   : {'question': 4, 'complaint': 1} -> question (4/5)
final label: question
```

Voting costs N times as much, so use it only where a mistake is expensive. Use an **odd** N so ties are rare, and always decide what happens when there is no clear majority. Here the answer is `escalate`.
Voting works best for **classification and yes or no** questions. Free-text answers are hard to count, so use a judge for those.

## Pattern 4 · Orchestrator and workers

A chain needs its steps in advance. What if you **cannot know** them? "Compare three tools" may need three lookups or six, depending on the request.

- The **orchestrator** is a model call that reads the goal and decides the subtasks **at run time**.
- The **workers** do the subtasks, side by side.
- A **last call** joins all the results into one answer.

```{raw} html
:file: ../diagrams/s24-orchestrator.html
```

**File: `4.orchestrator_workers.py`**

```python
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
```

**Output (typical):**

```text
orchestrator plan:
  1. Describe Docker Compose for a small team
  2. Describe Docker Swarm for a small team
  3. Describe Kubernetes for a small team
  4. Compare setup effort, scaling and cost
worker  | Describe Docker Compose for a small te -> Compose runs multi-container apps on one host with a single
worker  | Describe Docker Swarm for a small team -> Swarm clusters several Docker hosts with built-in services a
worker  | Describe Kubernetes for a small team   -> Kubernetes schedules pods across nodes with self-healing and
worker  | Compare setup effort, scaling and cost -> Compare setup effort, scaling and operating cost; recommend

SUMMARY: For a small team, Compose is the simplest and cheapest choice. Swarm adds easy clustering with a small ecosystem. Choose Kubernetes only when scale, self-healing and rolling updates justify its learning curve.
```

Reliability notes:

- **Limit the plan.** `max_length=4` means the orchestrator cannot start 400 workers.
- Give each worker **only what it needs**, a small context.
- The last call must see **all** the results.

This pattern leads to multi-agent systems ([Session 27](27-multi-agent-systems.md)), where the workers can be agents themselves.

## Pattern 5 · Evaluator and optimizer as a state machine

[Session 21](21-agent-fundamentals.md) showed reflection as a loop: write, judge, improve. For production, write that loop as an explicit **state machine**: named steps, named arrows between them, and
**one small function that picks the next step in plain code**. LangGraph is made for this.

```{raw} html
:file: ../diagrams/s24-graph.html
```

**File: `5.evaluator_optimizer.py`**

```python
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
```

**Output:**

```text
round 1: score 5/10 | 'Learn Docker and Kubernetes. A course for beginners.'
round 2: score 7/10 | 'Go from zero to deploying your first app on Kubernetes. Begi'
round 3: score 9/10 | 'Ship a real app to a live Kubernetes cluster in 8 weeks, sta'

FINAL : Ship a real app to a live Kubernetes cluster in 8 weeks, starting from zero. Learn containers by building.
SCORE : 9 after 3 round(s)
```

The last lines of the program print the graph you built, as text for any Mermaid viewer:

```text
graph TD;
	__start__([<p>__start__</p>]):::first
	generate(generate)
	evaluate(evaluate)
	__end__([<p>__end__</p>]):::last
	__start__ --> generate;
	evaluate -. &nbsp;done&nbsp; .-> __end__;
	evaluate -. &nbsp;again&nbsp; .-> generate;
	generate --> evaluate;
```

Why a state machine makes things more reliable:

- **Every path is visible and finite.** The loop cannot run forever, because `decide` stops it at `MAX_ROUNDS`.
- **The model never chooses the control flow.** It writes a draft and a score. Code decides what happens next.
- **You can test each step alone**, and test `decide` with no model.
- **You can save the state** after every step ([Session 23](23-failure-recovery.md)) and resume.
- **You can add a human step** ("ask a reviewer") on any arrow ([Session 13](13-human-in-the-loop.md)).

This is the key idea of the session: *the more freedom you give an agent, the more you must limit its paths.* Reliability does not come from trusting the model more. The model supplies **judgement inside a step**.
The graph supplies **structure between steps**.

## Pattern 6 · Safe tools

Most real damage from agents comes from **tools**, not from model text. A refund tool that runs twice pays twice. So the tool must protect itself, *whatever* the model asks for.
This example has no model: it is plain Python, and the output is real.

```{raw} html
:file: ../diagrams/s24-safetools.html
```

The `refund` function checks six things, in this order:

1. **Same request again?** Return the **first** result. Do not refund twice (idempotency).
2. **Are the arguments valid?** If not, refuse with a reason.
3. **Is the daily limit safe?** A hard cap in code.
4. **Is the amount big?** Then a person must approve.
5. **Dry run?** Show what would happen, change nothing.
6. **Otherwise do it**, and remember it.

**File: `6.safe_tools.py`**

```python
"""PATTERN 6: a safe tool. Most agent accidents happen inside tools, so the tool protects itself. No model needed."""

APPROVAL_LIMIT = 5000    # a refund above this needs a human
DAILY_LIMIT = 10000      # a hard cap per day, whoever asks

already_done = {}        # idempotency key -> the result of the first call
spent_today = 0


def refund(order_id, amount, idempotency_key, dry_run=False, approved=False):
    global spent_today

    # 1. the same request again? Return the FIRST result. Do not refund twice.
    if idempotency_key in already_done:
        return f"(repeat ignored) {already_done[idempotency_key]}"

    # 2. check the arguments
    if not order_id.isdigit():
        return f"REFUSED: order_id must be digits, got {order_id!r}"
    if not 0 < amount <= DAILY_LIMIT:
        return f"REFUSED: amount must be between 1 and {DAILY_LIMIT}, got {amount}"

    # 3. the hard daily limit, in code
    if spent_today + amount > DAILY_LIMIT:
        return f"REFUSED: daily limit {DAILY_LIMIT} would be exceeded (already {spent_today})"

    # 4. big amounts need a human
    if amount > APPROVAL_LIMIT and not approved:
        return f"NEEDS APPROVAL: refund of {amount} is above {APPROVAL_LIMIT}. Ask a human, then call again with approved=True."

    # 5. dry run: show what would happen, change nothing
    if dry_run:
        return f"DRY RUN: would refund {amount} for order {order_id}. Nothing was changed."

    # 6. do it, and remember it
    spent_today += amount
    result = f"refunded {amount} for order {order_id}"
    already_done[idempotency_key] = result
    return result


calls = [
    ("dry run first",               dict(idempotency_key="r1", order_id="8812", amount=3000, dry_run=True)),
    ("the real call",               dict(idempotency_key="r1", order_id="8812", amount=3000)),
    ("the SAME call again (retry)", dict(idempotency_key="r1", order_id="8812", amount=3000)),
    ("bad argument",                dict(idempotency_key="r2", order_id="88x2", amount=100)),
    ("negative amount",             dict(idempotency_key="r3", order_id="8812", amount=-50)),
    ("big refund, no approval",     dict(idempotency_key="r4", order_id="7001", amount=6000)),
    ("big refund, approved",        dict(idempotency_key="r4", order_id="7001", amount=6000, approved=True)),
    ("would pass the daily limit",  dict(idempotency_key="r5", order_id="7002", amount=2000)),
]
for label, args in calls:
    print(f"{label:<30} -> {refund(**args)}")
print("total refunded today:", spent_today)
```

**Real output:**

```text
dry run first                  -> DRY RUN: would refund 3000 for order 8812. Nothing was changed.
the real call                  -> refunded 3000 for order 8812
the SAME call again (retry)    -> (repeat ignored) refunded 3000 for order 8812
bad argument                   -> REFUSED: order_id must be digits, got '88x2'
negative amount                -> REFUSED: amount must be between 1 and 10000, got -50
big refund, no approval        -> NEEDS APPROVAL: refund of 6000 is above 5000. Ask a human, then call again with approved=True.
big refund, approved           -> refunded 6000 for order 7001
would pass the daily limit     -> REFUSED: daily limit 10000 would be exceeded (already 9000)
total refunded today: 9000
```

Go through the lines:

- The **dry run** shows the effect and changes nothing. Let the agent do a dry run first, and show it to a person.
- The **retry** with the same `idempotency_key` did **not** refund again. This protects you from model retries, network retries and double clicks ([Session 23](23-failure-recovery.md)).
- Bad input is **refused with a reason** the model can read and fix.
- The big refund returned **`NEEDS APPROVAL`**, which tells the model to ask a person. After approval, the same call worked.
- The **daily limit** is the last line of defence. Even an approved, valid refund cannot push the total past 10,000. The model cannot argue with it.

Add more as needed: a **timeout** on every call, **rate limits**, an **allow-list** of values (only known order ids), **read-only tools by default** with a separate, more guarded set of write tools, and a log of who did what and when.

:::{warning}
A rule written in a prompt ("never refund more than 5000") is a **request**. A rule written in the tool is a **guarantee**. Put every safety rule that must hold in code.
:::

## Putting patterns together

Real systems mix them. A support agent might **route** the message, run the **refund chain with gates**, call the **refund tool** with limits and approval, **vote** on whether the message is abusive, and keep the whole flow in a
**state machine** with a saved checkpoint and a human-review step.

| Layer | Pattern |
|---|---|
| Entry | routing, input checks |
| Flow | chain, state machine |
| Quality | evaluator and optimizer, voting, sectioning checks |
| Action | safe tools, approval, limits |
| Failure | retries, fallbacks, checkpoints, hand over ([Session 23](23-failure-recovery.md)) |
| Visibility | logs and traces for every step |

## Common mistakes

- **Putting policy in the prompt.** Refund windows, price limits and permissions belong in code.
- **Reaching for an agent loop first.** For a fixed process, a chain with gates is cheaper, faster and easier to test.
- **Routing with no confidence and no fallback.** A wrong route sends the customer to the wrong specialist with no safety net.
- **A router that can return any text.** Use a `Literal` and check it.
- **Voting with an even N, or with no tie rule.** Decide what to do when there is no majority.
- **An orchestrator with no limit on subtasks.** Cost and time explode. Limit the plan.
- **An improve-and-judge loop with no round limit.** The loop must end in code.
- **Letting the model call write tools directly.** Wrap them: check, limit, ask for approval, add idempotency keys.
- **No dry run for destructive actions.** Preview first.
- **Not logging gate failures and route choices.** They show where the system struggles.
- **Skipping tests because "it is an LLM".** Gates, route tables, `decide` functions and safe tools are ordinary code. Test them.

## Try it yourself

1. In `1.prompt_chain.py`, add a gate that sends refunds of orders where `paid` is above 6000 to a person. Where does it go, and what should it return?

   <details class="solution">
   <summary>Answer</summary>

   After gate 2 and before the second model call: `if order["paid"] > 6000: return "ESCALATE: high-value refund needs a human"`. It returns a clear marker, not model-written text, so the calling system can pass the case to a person.

   </details>

2. Add a fourth route `abuse` to `2.routing.py`. What else must change so abusive messages never get a model-written reply?

   <details class="solution">
   <summary>Answer</summary>

   Add `"abuse"` to the `Literal`, and handle it **before** the specialist call: `if route.kind == "abuse": return "[flagged for a human]"`. Do not write a specialist prompt for it. A model that replies politely to abuse can make things worse.

   </details>

3. In `3.parallel.py`, `asyncio.gather` runs three checks together. If the policy check takes 2 seconds and the others 1 second, how long does the step take?

   <details class="solution">
   <summary>Answer</summary>

   About 2 seconds, the time of the **slowest** check, not 4 seconds (the sum). That is the speed gain of parallel work. Add `return_exceptions=True` if one failed check should not cancel the others.

   </details>

4. In `5.evaluator_optimizer.py`, set `MAX_ROUNDS = 2`. What does the graph return if the second score is still 7?

   <details class="solution">
   <summary>Answer</summary>

   It stops after round 2 and returns the round-2 draft with score 7, because `decide` returns `"done"` when `round >= MAX_ROUNDS`. You get the best draft so far, not an endless loop. Log that it stopped because of the limit and not because of quality.

   </details>

5. In `6.safe_tools.py`, why is the idempotency key checked **before** the arguments?

   <details class="solution">
   <summary>Answer</summary>

   A repeated request should return the **first result** whatever else has changed since, for example the daily limit having been reached. If checking ran first, a real retry of a request that already worked could be refused, and the caller would think the refund failed when it actually happened.

   </details>

6. Which pattern would you use for each: (a) summarise 12 PDFs and merge the summaries, (b) check an answer for tone, policy and personal data, (c) a 5-step onboarding that must always run in order, (d) decide whether a ticket is urgent when you are not sure?

   <details class="solution">
   <summary>Answer</summary>

   (a) orchestrator and workers (or a plain parallel map and merge, since the 12 subtasks are already known). (b) sectioning. (c) prompt chain with gates. (d) voting, with a hand over when there is no majority.

   </details>

7. A teammate says: "We trust the model to refuse refunds above 5000, it is in the system prompt." What do you answer?

   <details class="solution">
   <summary>Answer</summary>

   A rule in a prompt is not enforced. It can be ignored by mistake, in a long conversation, or on purpose (prompt injection). Enforce the limit **in the tool**, as `refund` does, and keep the prompt rule only as a hint so the model behaves well before it hits the wall.

   </details>
