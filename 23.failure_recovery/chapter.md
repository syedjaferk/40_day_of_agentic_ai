# Session 23 · Failure Recovery and Human Feedback in Agents

% Add the class video here once it is uploaded (same iframe block as the other sessions).

## The big idea

An agent that works in a demo and breaks in real life is not an agent. It is a magic trick. In real life:

- the model provider says **429 Too Many Requests** at 3 p.m.,
- a tool **times out**,
- the model writes JSON with **one comma missing**,
- a customer record **does not exist**,
- the program **crashes** at step 7 of 8,
- the model does something that is **technically right and clearly wrong**.

An agent makes dozens of calls for one task, so failures are **normal**, not rare. A reliable agent is not one that never fails. It is one that **recovers**:
it retries what is temporary, corrects what it got wrong, stops at what is hopeless, and asks a **person** when it is unsure.

**Everyday example:** a delivery rider. The road is blocked: wait, then try again (**transient**). The customer gave a wrong address: the rider cannot fix that, so he calls
(**ask**). The bike gets a puncture halfway: the parcels already delivered stay delivered, he does not restart the route (**checkpoint**). The parcel is glass and the
customer does not answer: call the shop, do not leave it on the road (**escalate**).

```{raw} html
:file: ../diagrams/s23-taxonomy.html
```

:::{note}
Every example below is one complete file. Copy it, save it, and run it. Examples 1, 2, 3 and 5 need **no model**, so their outputs are **real**.
Examples 4 and 6 call a model (setup is the three lines at the top of each file). The retry and checking logic is real, and the model's exact words are "typical output".
:::

## 1. First question: is it worth retrying?

Before you write any recovery code, sort the error into one of four kinds:

| Kind | Examples | What to do | Retry? |
|---|---|---|---|
| **Temporary** | rate limit (429), timeout, 502 or 503, connection reset | wait and try again | **Yes**, with a growing wait |
| **Model mistake** | broken JSON, a tool that does not exist, a wrong argument | show the model its error, ask again | Yes, with the error added |
| **Permanent** | 400 bad request, 403 forbidden, 404 not found | report it clearly, do not repeat | **No** |
| **Risky or unclear** | an action you cannot undo, an unclear request | ask a person | No: hand over |

Retrying a permanent error only wastes time and money. It can even do harm: a payment retried ten times. So we use two kinds of exception:

- `TransientError` means "try again later".
- `PermanentError` means "do not try again".

Your tool code turns raw errors into these two: HTTP 429 and 503 become `TransientError`, HTTP 400 and 404 become `PermanentError`.

## 2. Retry with a growing wait and a little randomness

The idea is simple. When a call fails for a temporary reason, **wait, then try again**. Wait longer each time.

- **Growing wait** (exponential backoff): wait 1, 2, 4, 8 seconds. A busy service needs time to breathe.
- **A cap** (`max_delay`): never wait more than, say, 30 seconds.
- **Jitter**: change each wait by a random plus or minus 25 percent. If 1,000 clients all fail together and all retry after exactly 2 seconds, they hit the service together again. Randomness spreads them out.

```{raw} html
:file: ../diagrams/s23-backoff.html
```

**File: `1.retry_backoff.py`** (it does not really sleep, it only prints the wait, so it runs instantly)

```python
"""Retry only what is worth retrying. Wait longer after each failure. Add a little randomness (jitter)."""
import random
import time


class TransientError(Exception):
    """A temporary problem: a rate limit, a timeout. Trying again can work."""


class PermanentError(Exception):
    """A real problem: a bad request, an unknown id. Trying again will not help."""


def retry(fn, attempts=4, base_delay=1.0, max_delay=30.0, wait=time.sleep):
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except TransientError as err:
            if attempt == attempts:
                raise                                        # out of attempts: tell the caller
            delay = min(max_delay, base_delay * 2 ** (attempt - 1))   # 1, 2, 4, 8 ... seconds, with a cap
            delay = delay * random.uniform(0.75, 1.25)               # jitter: plus or minus 25 percent
            print(f"   attempt {attempt} failed ({err}); waiting {delay:.2f}s")
            wait(delay)


def make_flaky_api(failures):
    """Fails with a rate limit `failures` times, then works."""
    calls = []

    def api():
        calls.append(1)
        if len(calls) <= failures:
            raise TransientError("429 too many requests")
        return "ok"

    api.calls = calls
    return api


random.seed(7)                       # same jitter on every run
no_wait = lambda seconds: None       # do not really sleep, so the demo runs instantly

print("1. two rate limits, then success")
api = make_flaky_api(2)
print("   result:", retry(api, wait=no_wait), "after", len(api.calls), "calls")

print("\n2. the service never recovers (4 attempts, then give up)")
api = make_flaky_api(99)
try:
    retry(api, attempts=4, wait=no_wait)
except TransientError as err:
    print(f"   gave up after {len(api.calls)} calls: {err}")

print("\n3. a permanent error is NOT retried")
calls = []


def bad_request():
    calls.append(1)
    raise PermanentError("400 invalid customer id")


try:
    retry(bad_request, wait=no_wait)
except PermanentError as err:
    print(f"   raised immediately after {len(calls)} call: {err}")

print("\n4. the delays without jitter, capped at 30 seconds")
print("  ", [min(30, 1.0 * 2 ** n) for n in range(7)])
```

**Real output:**

```text
1. two rate limits, then success
   attempt 1 failed (429 too many requests); waiting 0.91s
   attempt 2 failed (429 too many requests); waiting 1.65s
   result: ok after 3 calls

2. the service never recovers (4 attempts, then give up)
   attempt 1 failed (429 too many requests); waiting 1.08s
   attempt 2 failed (429 too many requests); waiting 1.57s
   attempt 3 failed (429 too many requests); waiting 4.07s
   gave up after 4 calls: 429 too many requests

3. a permanent error is NOT retried
   raised immediately after 1 call: 400 invalid customer id

4. the delays without jitter, capped at 30 seconds
   [1.0, 2.0, 4.0, 8.0, 16.0, 30, 30]
```

How to read it:

- The waits were about 1, 2 and 4 seconds, each moved a little by jitter.
- In case 2 the **last** error is raised again with `raise`. After the final attempt the caller **must** know it failed.
- In case 3 only **one** call was made. A 400 fails the same way every time.

:::{tip}
Many libraries already retry for you. The Groq and OpenAI clients take `max_retries`, and LangChain models take `max_retries=3`. Check first, so you do not retry 3 times inside 3 times (that is 9 calls).
:::

**Retry is only safe when repeating is harmless.** Reading a record twice is fine. Charging a card twice is not. For actions that change something, send an **idempotency key**: a unique id for the
intent, like `order-8812-refund`. The service sees the same key again and ignores the repeat. If the service has no such key, check "did it already happen?" before retrying.

## 3. Fallbacks: a weaker answer is better than no answer

When retrying does not help, **switch to something else**. Keep a list of options, best first, and try them in order.

```{raw} html
:file: ../diagrams/s23-fallback.html
```

**File: `2.fallbacks.py`**

```python
"""When one option fails, try the next one. Also: the LangChain way, with_fallbacks()."""
from langchain_core.runnables import RunnableLambda


def try_in_order(options):
    """options is a list of (name, function). Returns (name, answer) from the first one that works."""
    errors = []
    for name, fn in options:
        try:
            return name, fn()
        except Exception as err:
            errors.append(f"{name}: {err}")
    raise RuntimeError("every option failed: " + " | ".join(errors))


def primary_model():
    raise TimeoutError("primary model timed out")


def backup_model():
    raise ConnectionError("backup provider is down")


def cache():
    return "(cached answer from yesterday) Refunds are possible within 7 days."


def canned():
    return "Sorry, I cannot look that up right now. A person will reply by email."


print("A. try the options in order")
name, answer = try_in_order([("primary", primary_model), ("backup", backup_model), ("cache", cache), ("canned", canned)])
print(f"   answered by: {name}\n   {answer}")

print("\nB. all options fail")
try:
    try_in_order([("primary", primary_model), ("backup", backup_model)])
except RuntimeError as err:
    print("   ", err)

print("\nC. LangChain: with_fallbacks() tries the next runnable when the first one raises")


def strong(text):
    raise RuntimeError("rate limited")


chain = RunnableLambda(strong).with_fallbacks([RunnableLambda(lambda text: f"small model says: {text.upper()}")])
print("   ", chain.invoke("hello"))
```

**Real output:**

```text
A. try the options in order
   answered by: cache
   (cached answer from yesterday) Refunds are possible within 7 days.

B. all options fail
    every option failed: primary: primary model timed out | backup: backup provider is down

C. LangChain: with_fallbacks() tries the next runnable when the first one raises
    small model says: HELLO
```

- Case A: the main model and the backup both failed, so the **cache** answered. The function also returns **which** option answered (`cache`). Log it, so you notice when the main model has been down for an hour.
- Case B: when everything fails, the error lists **every** attempt. That is what you need at 2 a.m.
- Case C: LangChain has this built in. `model.with_fallbacks([other_model])` works on any runnable. Use it for "strong model first, cheaper model next".

**Design the list with care.** Every step must be *safe*. A cached FAQ answer is fine. A cached **price** may be wrong. A guessed **medicine dose** is dangerous. For risky answers the last step is an honest message ("I cannot answer that right now") and a handover to a person, not a guess.

## 4. Circuit breaker: stop calling a service that is down

If a service is down, retrying every call for every user makes things worse. You waste time (each call waits for its timeout) and you flood the service just as it tries to recover.

A **circuit breaker** is like the fuse in your house. It watches for failures, and after a few in a row it **opens** and **fails fast** for a while, without calling the service at all.

- **closed**: normal, calls go through.
- **open**: too many failures, calls fail at once.
- **half-open**: the wait is over, allow **one** trial call. If it works, close. If it fails, open again.

```{raw} html
:file: ../diagrams/s23-breaker.html
```

**File: `3.circuit_breaker.py`** (it uses a fake clock, so you can see time pass instantly)

```python
"""A circuit breaker stops you from calling a service that is down. A fake clock makes the timing easy to see."""


class CircuitBreaker:
    def __init__(self, threshold, cooldown, clock):
        self.threshold = threshold      # how many failures in a row open the circuit
        self.cooldown = cooldown        # seconds to stay open
        self.clock = clock              # a function that returns the current time
        self.failures = 0
        self.opened_at = 0
        self.state = "closed"           # closed = normal, open = fail fast, half-open = one trial call

    def call(self, fn):
        if self.state == "open":
            if self.clock() - self.opened_at < self.cooldown:
                raise RuntimeError("circuit open: failing fast without calling the service")
            self.state = "half-open"    # cooldown is over: allow ONE trial call
        try:
            result = fn()
        except Exception:
            self.failures += 1
            if self.state == "half-open" or self.failures >= self.threshold:
                self.state = "open"
                self.opened_at = self.clock()
            raise
        self.failures = 0
        self.state = "closed"           # a success closes the circuit
        return result


now = 0                                  # our fake clock, in seconds
service_up = False
service_calls = 0
breaker = CircuitBreaker(threshold=3, cooldown=30, clock=lambda: now)


def service():
    global service_calls
    service_calls += 1
    if not service_up:
        raise ConnectionError("connection refused")
    return "ok"


def attempt(label):
    try:
        result = breaker.call(service)
    except Exception as err:
        result = f"{type(err).__name__}: {err}"
    print(f"t={now:>3}s  {label:<28} state={breaker.state:<9} -> {result}")


for i in range(1, 6):
    attempt(f"call {i} (service down)")
now = 10
attempt("call 6 (cooldown not over)")
print(f"        the service was really called {service_calls} times so far")
now = 31
attempt("call 7 (trial, still down)")
service_up = True
now = 70
attempt("call 8 (trial, service back)")
attempt("call 9")
```

**Real output:**

```text
t=  0s  call 1 (service down)        state=closed    -> ConnectionError: connection refused
t=  0s  call 2 (service down)        state=closed    -> ConnectionError: connection refused
t=  0s  call 3 (service down)        state=open      -> ConnectionError: connection refused
t=  0s  call 4 (service down)        state=open      -> RuntimeError: circuit open: failing fast without calling the service
t=  0s  call 5 (service down)        state=open      -> RuntimeError: circuit open: failing fast without calling the service
t= 10s  call 6 (cooldown not over)   state=open      -> RuntimeError: circuit open: failing fast without calling the service
        the service was really called 3 times so far
t= 31s  call 7 (trial, still down)   state=open      -> ConnectionError: connection refused
t= 70s  call 8 (trial, service back) state=closed    -> ok
t= 70s  call 9                       state=closed    -> ok
```

Read it as a story. Three failures **opened** the circuit. Calls 4, 5 and 6 failed **at once** without touching the service (it was called only **3** times). After 30 seconds the breaker allowed one trial (call 7). It failed, so the
circuit opened again. At t=70 the next trial worked, so the circuit **closed** and normal traffic came back.

For an agent, use the breaker together with a fallback. When the circuit for `search_api` is open, the tool answers "search is temporarily unavailable" at once, and the model can pick another route or tell the user.

## 5. Model mistakes: show the model its own error

Sometimes the model is wrong in a way your code can **see**: broken JSON, a number out of range, a missing field. Do not crash and do not give up. **Add the error to the prompt and ask again.**
(You saw the same idea in [Session 22](22-autonomous-agent-loops.md), where a parse error went back to the model.)

```{raw} html
:file: ../diagrams/s23-reask.html
```

**File: `4.validation_retry.py`**

```python
"""The model's reply is data. If it breaks the rules, show the model its own mistake and ask again."""
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field, ValidationError

load_dotenv()
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)


class Ticket(BaseModel):
    category: str = Field(pattern="^(billing|technical|account)$")
    priority: int = Field(ge=1, le=3)
    summary: str = Field(min_length=5, max_length=80)


def extract_ticket(email, max_tries=3):
    prompt = ("Read the support email. Reply with ONLY a JSON object with these keys: "
              "category (billing, technical or account), priority (1 urgent, 2 normal, 3 low), "
              f"summary (max 80 characters).\n\nEmail:\n{email}")
    for attempt in range(1, max_tries + 1):
        raw = llm.invoke(prompt).content.strip().removeprefix("```json").removesuffix("```").strip()
        try:
            ticket = Ticket.model_validate_json(raw)
            print(f"attempt {attempt}: valid -> {ticket}")
            return ticket
        except ValidationError as err:
            problems = "; ".join(f"{e['loc'][0]}: {e['msg']}" for e in err.errors())
            print(f"attempt {attempt}: INVALID -> {problems}")
            prompt += (f"\n\nYour previous reply was:\n{raw}\nIt was rejected because: {problems}\n"
                       "Reply again with ONLY the corrected JSON object.")
    raise ValueError(f"no valid ticket after {max_tries} tries")


if __name__ == "__main__":
    extract_ticket("Hi, I was charged twice for the Docker course and I need this fixed today please!")
```

**Output** (the checking is real. The model's first two bad replies are a scripted example of typical mistakes):

```text
attempt 1: INVALID -> category: String should match pattern '^(billing|technical|account)$'; priority: Input should be less than or equal to 3
attempt 2: INVALID -> summary: Field required
attempt 3: valid -> category='billing' priority=1 summary='Charged twice for the Docker course'
```

The first reply used a category that is not allowed and a priority that is too big. The error said **exactly which fields** were wrong. The second reply forgot a field. The third was valid.
Pydantic's messages work well as prompts because they are short and specific.

:::{tip}
If your provider supports **structured output** (JSON mode, see [Session 9](09-data-validation.md)), use it first. It prevents most format errors. Keep this check-and-ask-again loop as the safety net for the rest, such as values that are valid JSON but break your business rules.
:::

## 6. Crashes: save progress, then resume

A 20-minute agent run crashes at minute 18. If you start over, you lose 18 minutes and 18 minutes of tokens, and you repeat side effects such as emails and downloads. Instead, **save after every finished step**, and on restart **skip what is already done**.

```{raw} html
:file: ../diagrams/s23-checkpoint.html
```

**File: `5.checkpoint_resume.py`**

```python
"""Save the result of every finished step. After a crash, the next run carries on instead of starting over.

    python 5.checkpoint_resume.py 4     # crash while doing step 4
    python 5.checkpoint_resume.py       # run again: it resumes
"""
import json
import sys
from pathlib import Path

CHECKPOINT = Path("checkpoint.json")
STEPS = ["fetch invoice list", "download PDF for #101", "download PDF for #102", "download PDF for #103", "zip everything"]
CRASH_AT = int(sys.argv[1]) if len(sys.argv) > 1 else None     # pretend the machine dies on this step (1 to 5)


def do(step):
    return f"done: {step}"


done = json.loads(CHECKPOINT.read_text()) if CHECKPOINT.exists() else {}
print(f"starting with {len(done)} step(s) already finished")

for number, step in enumerate(STEPS, start=1):
    if step in done:
        print(f"  {number}. {step:<24} skipped (already done)")
        continue
    if number == CRASH_AT:
        raise SystemExit(f"  {number}. {step:<24} *** CRASH ***")
    done[step] = do(step)
    CHECKPOINT.write_text(json.dumps(done))              # save AFTER each step, so at most one step is lost
    print(f"  {number}. {step:<24} {done[step]}")

CHECKPOINT.unlink()
print("all steps finished, checkpoint removed")
```

Run it twice:

```bash
python 5.checkpoint_resume.py 4     # crash while doing step 4
python 5.checkpoint_resume.py       # run again
```

**Real output:**

```text
starting with 0 step(s) already finished
  1. fetch invoice list       done: fetch invoice list
  2. download PDF for #101    done: download PDF for #101
  3. download PDF for #102    done: download PDF for #102
  4. download PDF for #103    *** CRASH ***
-- rerun
starting with 3 step(s) already finished
  1. fetch invoice list       skipped (already done)
  2. download PDF for #101    skipped (already done)
  3. download PDF for #102    skipped (already done)
  4. download PDF for #103    done: download PDF for #103
  5. zip everything           done: zip everything
all steps finished, checkpoint removed
```

The second run **skipped three finished steps** and did only the last two. Rules for good checkpoints:

- **Save after each step**, so at most one step is lost.
- Make steps **safe to repeat**. If the crash comes *after* the work but *before* the save, doing it again must do no harm.
- Save the **results**, not just "done". Later steps may need earlier results.
- In an agent, the **list of messages** is the state. LangGraph's `checkpointer` ([Session 10](10-memory.md), [Session 13](13-human-in-the-loop.md)) saves it after every step, and a `thread_id` resumes the run. Use `SqliteSaver` or a database saver, not `InMemorySaver`, so the state survives a restart.

## 7. Human feedback: sometimes the best recovery is a person

Some problems code cannot fix: the request is unclear, the policy is ambiguous, the stakes are high. A person is the right recovery step. You already know **approval gates** ([Session 13](13-human-in-the-loop.md)).
This session adds the **feedback loop**: the person does not only say yes or no, they **tell the agent what to change**.

```{raw} html
:file: ../diagrams/s23-feedback.html
```

**File: `6.human_feedback.py`** (run it with `--demo` to replay a scripted reviewer, so you do not have to type)

```python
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
```

**Typical output** of `python 6.human_feedback.py --demo`:

```text
--- DRAFT ---
Dear customer, we regret to inform you that your course access is under review. Kindly await further communication.
-------------
reviewer> too formal, make it friendlier

--- DRAFT ---
Hi! Sorry for the trouble. We are checking your account and will get your Docker course unlocked soon.
-------------
reviewer> mention the 7 day refund window

--- DRAFT ---
Hi! Sorry for the trouble. We are unlocking your Docker course now. If you want a refund instead, you can ask within 7 days.
-------------
reviewer> approve

approved after 3 round(s). Feedback kept for next time: ['too formal, make it friendlier', 'mention the 7 day refund window']
```

Three design points:

1. **Comments in, better draft out.** Free-text feedback helps more than yes or no, and the model is good at applying it.
2. **A round limit** (`MAX_ROUNDS`). If three rounds do not satisfy the reviewer, a person should write it. Never loop forever.
3. **Keep the feedback.** `feedback_log` is valuable. If "too formal" shows up again and again, your **system prompt** is wrong. Save the comments, then use them as examples, test cases, or prompt fixes ([Session 5](05-prompt-engineering.md)).

### When should the agent ask for help?

```{raw} html
:file: ../diagrams/s23-escalation.html
```

A confident wrong answer is worse than a question. Give the agent **permission and a way to ask**: a tool `ask_human(question)`, or an output state `needs_help`. Then write the rules in the system prompt:
"If the request is unclear, ask one question. If a step has failed three times, stop and report what you tried. Never guess an id, an amount or a date."

## 8. Putting it together: a recovery checklist

| Layer | Question | Tool |
|---|---|---|
| Call | Was it a blip? | retry with growing wait and jitter (temporary errors only) |
| Service | Is it down? | circuit breaker, fallback list |
| Output | Is the model's data valid? | check and ask again (at most 3 tries) |
| Tool | Did a tool fail? | return the error as an observation, with the fix ([Session 22](22-autonomous-agent-loops.md)) |
| Run | Did the program die? | save after each step, resume |
| Decision | Is this safe and clear? | approval, feedback loop, hand over |
| Always | How will I know? | log every retry, fallback, re-ask and handover, and count them |

**Count your recoveries.** A system that quietly retries ten times for every request looks healthy but is one bad day from an outage. A chart of "retries per hour" and "fallback used" is an early warning.

## Common mistakes

- **Retrying everything.** A 400 or 404 will not get better. Sort the error first.
- **Retrying with no limit or no wait.** An endless fast loop is an outage you cause yourself.
- **No jitter.** All clients retry together and knock the service over again.
- **Retrying actions that change things** (payments, emails). Use an idempotency key or check first.
- **Retries inside retries.** The library retries 3 times, your code 3 times, the agent loop 3 times: 27 calls. Know which layers retry.
- **Silent fallbacks.** If you never log which option answered, you will not notice the main one has been down for days.
- **An unsafe fallback.** A stale cache with a wrong price, or a canned "yes" to a medical question, is worse than an error.
- **Hiding the final error.** After the last attempt, raise it so the caller can react.
- **Vague errors to the model.** "Error" teaches nothing. Say what was wrong and what is allowed.
- **Unlimited feedback rounds.** Set a limit, then hand over.
- **Checkpoints only in memory.** A crash erases them. Save to a file or a database.
- **Never reading the feedback.** The comments are free training material.

## Try it yourself

1. In `1.retry_backoff.py`, change `random.uniform(0.75, 1.25)` to `1`. What do the waits become, and why is jitter useful in production?

   <details class="solution">
   <summary>Answer</summary>

   Exactly 1.00, 2.00 and 4.00 seconds. Without jitter, every client that failed at the same moment retries at the same moment. That crowd (a **thundering herd**) overloads the recovering service again. Random jitter spreads the retries out.

   </details>

2. In `3.circuit_breaker.py`, change `threshold=3` to `threshold=1`. What changes in the output, and what is the downside?

   <details class="solution">
   <summary>Answer</summary>

   The circuit opens after the **first** failure, so call 2 already fails fast. The downside: one harmless blip blocks all calls for the whole wait (here 30 seconds). A threshold of 3 to 5 gives fewer false alarms for a little extra load.

   </details>

3. Write a function that turns a `requests.HTTPError` into a `TransientError` or a `PermanentError`.

   <details class="solution">
   <summary>Answer</summary>

   ```python
   def classify(err):
       code = err.response.status_code if err.response is not None else None
       if code in (408, 425, 429, 500, 502, 503, 504):
           raise TransientError(str(err)) from err
       raise PermanentError(str(err)) from err
   ```

   Connection errors and timeouts (`requests.ConnectionError`, `requests.Timeout`) are temporary too. Other 4xx codes are permanent.

   </details>

4. In `4.validation_retry.py`, what happens if you set `max_tries=1` and the first reply is invalid? Is `ValueError` the right error to raise?

   <details class="solution">
   <summary>Answer</summary>

   It raises `ValueError("no valid ticket after 1 tries")` at once. A specific error class (for example `TicketExtractionError`) is clearer for the caller, and the message should include the last problems found, so the logs show *why* it failed.

   </details>

5. Run `python 5.checkpoint_resume.py 2`, then `python 5.checkpoint_resume.py 4`, then `python 5.checkpoint_resume.py`. How many steps does each run do?

   <details class="solution">
   <summary>Answer</summary>

   The first does step 1 and crashes at step 2 (1 step done). The second skips step 1, does steps 2 and 3, and crashes at 4 (2 more). The last starts with 3 done and does steps 4 and 5. Each step ran **once** in total, even though there were three starts.

   </details>

6. Which kind of failure is each: (a) HTTP 503 from the search API, (b) the model calls `search_web` but your tool is named `web_search`, (c) "customer id 99999 not found", (d) the agent wants to delete all invoices of 2023?

   <details class="solution">
   <summary>Answer</summary>

   (a) temporary: retry with a growing wait. (b) model mistake: return a message that lists the real tool names. (c) permanent: report it, do not retry, ask for the right id. (d) risky: needs a person's approval before any deletion.

   </details>

7. In `6.human_feedback.py`, save a note when the reviewer types `reject`. Where do you store it, and how does it help later?

   <details class="solution">
   <summary>Answer</summary>

   Add `{"complaint": ..., "draft": ..., "reason": ...}` as one line to a JSON-lines file or a database table. Later, turn the most common reasons into **rules in the system prompt**, use accepted edits as **examples in the prompt**, and keep the rejected cases as a **test set** for new prompt versions.

   </details>
