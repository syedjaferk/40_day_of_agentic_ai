# Session 22 · Autonomous Agent Loops: ReAct Built from Scratch

% Add the class video here once it is uploaded (same iframe block as the other sessions).

## The big idea

[Session 21](21-agent-fundamentals.md) built a ReAct loop on native tool calling. Today you build the **text-based** version: a complete ReAct agent in about 120 lines of plain
Python, with no framework. Writing it once is the best way to understand every agent library you will ever use, because they all contain this same loop.

You will write four things:

1. the **prompt** that teaches the model the format,
2. the **parser** that reads the model's text,
3. the **loop** that runs tools and feeds results back,
4. the **guards** that stop it from failing badly.

**Everyday example:** a new employee with a checklist and a phone. The checklist is the **prompt** ("when you need information, say which department
you will call and what you will ask"). You are the **switchboard**: you read what they say (**parse**), make the call (**run the tool**), and read the answer back to them
(**observation**). And because new employees sometimes get stuck, you also set rules: "if you call the same number three times, stop", "after 8 calls, come and
tell me" (**guards**).

```{raw} html
:file: ../diagrams/s22-prompt.html
```

:::{note}
Files are in `code/22-react-from-scratch/`. **No model is needed** for `2.parser_tests.py` and `3.loop_guards.py`: the second uses a **fake model that
misbehaves on purpose** (`fake_llm.py`), so you can test the safety code for free, and every output of those two is real. For `1.react_from_scratch.py` and
`4.langchain_agent.py` the tool calls and step logic come from running the real code against a scripted model; the model's wording is "typical output".
:::

## 1. The prompt: teach the model a format

A text-based agent works because the model follows a **format**. This is the exact prompt the agent sends (printed from the code, with the question
`What is 2 + 2?` and one step already in the scratchpad):

```text
Answer the question as well as you can. You may use these tools:

- calculator: Evaluate arithmetic such as '3 * 120 + 4 * 15'. Input: the expression.
- search_catalog: Look up the price and stock of a shop item (notebook, pen, bag, lamp). Input: the item name.

Use EXACTLY this format:

Thought: what you are thinking, and what you need next
Action: the tool name, one of [calculator, search_catalog]
Action Input: the input for the tool (plain text, or a JSON object)
Observation: (the tool result will appear here. Never write this line yourself)
... (Thought / Action / Action Input / Observation can repeat)
Thought: I now know the answer
Final Answer: the answer to the original question

Rules: never guess facts or numbers, use a tool. If a tool returns an error, read it and try again differently.

Question: What is 2 + 2?
Thought: add
Action: calculator
Action Input: 2 + 2
Observation: 4
```

Four ingredients:

| Part | Purpose |
|---|---|
| **Tool list** (name + description) | the model chooses tools only from what is written here, so the descriptions matter |
| **Format** | the exact lines the parser will look for |
| **Rules** | "never guess", and "if a tool errors, try differently" (this one invites self-correction) |
| **Scratchpad** | everything that happened so far. It starts empty and grows by one block per step |

The model is called **again from the top** at every step with the *whole* prompt. It has no memory between calls
([Session 10](10-memory.md)). The scratchpad *is* its memory for this task. That is also why long runs get expensive
([Session 14](14-context-management.md)).

### Stopping the model from inventing results

There is a classic bug: the model writes `Action: ...` and then **keeps going**, inventing the `Observation:` itself and even a final answer, without ever calling the
tool. The cure is a **stop sequence**:

```python
reply = self.llm.invoke(self._prompt(question, scratchpad), stop=["\nObservation:"])
```

The model stops generating at the moment it would write `Observation:`. We also **cut the text** at that point in the parser, in case a model ignores the stop sequence.

## 2. The parser: the fragile part

The model's output is free text. The parser turns it into a decision:

```python
FINAL = re.compile(r"Final Answer:\s*(.*)", re.S)
ACTION = re.compile(r"Action:\s*(.+?)\s*\n\s*Action Input:\s*(.*)", re.S)

def parse(text):
    text = text.split("\nObservation:")[0]                 # cut off any invented observation
    act, fin = ACTION.search(text), FINAL.search(text)
    if fin and (not act or fin.start() < act.start()):
        return "final", fin.group(1).strip()
    if act:
        ...
        return "action", thought, act.group(1).strip(), act.group(2).strip().split("\n")[0].strip()
    raise ParseError("I could not find 'Action:' and 'Action Input:' or 'Final Answer:' in my last reply.")
```

```{raw} html
:file: ../diagrams/s22-parse.html
```

Real models write messy text: extra spaces, JSON inputs, a few lines of explanation. **Test the parser with messy text.** `2.parser_tests.py` needs no model:

```bash
python 2.parser_tests.py
```

**Output (real):**

```text
clean action                     -> ('action', 'I need the price.', 'search_catalog', 'notebook')
extra spaces and blank lines     -> ('action', 'check   price', 'search_catalog', 'notebook price')
JSON input                       -> ('action', 'add them', 'calculator', '{"expression": "3 * 120 + 4 * 15"}')
model invents an Observation     -> ('action', 'look it up', 'search_catalog', 'pen')
final answer                     -> ('final', '420 rupees')
final answer on several lines    -> ('final', 'Total is 420 rupees.\nBoth items are in stock.')
chatty, no format                -> ParseError: I could not find 'Action:' and 'Action Input:' or 'Final Answer:' in my last reply.
action without input             -> ParseError: I could not find 'Action:' and 'Action Input:' or 'Final Answer:' in my last reply.
```

Look at the fourth line: the model wrote an invented `Observation: a pen costs 1 rupee` and even a `Final Answer: 1 rupee`, but the parser **cut** them off and returned only
the action. The agent will run the real tool, not believe the invented result. This single line of defence prevents a whole class of hallucinated answers.

The last two lines raise `ParseError`. The agent does **not** crash on them: it feeds the problem back to the model (next section).

## 3. The loop

```python
def run(self, question):
    steps, scratchpad, seen, started = [], "", set(), time.time()
    for n in range(1, self.max_steps + 1):
        if time.time() - started > self.timeout_s:        return Result("I ran out of time.", steps, "timeout")
        if len(scratchpad) > self.budget_chars:           return Result("I used up my working-memory budget.", steps, "budget")

        reply = self.llm.invoke(self._prompt(question, scratchpad), stop=["\nObservation:"])      # THINK
        text = getattr(reply, "content", reply)
        try:
            kind, *rest = parse(text)
        except ParseError as err:                          # tell the model what was wrong, then loop again
            scratchpad += f"{text.strip()}\nObservation: format error: {err} Reply again using the exact format.\n"
            continue

        if kind == "final":
            return Result(rest[0], steps, "final_answer")

        thought, tool, tool_input = rest
        if (tool, tool_input) in seen:                     # same call again: stuck
            return Result("I am repeating myself and stopped.", steps, "repeated_action")
        seen.add((tool, tool_input))

        observation = self._run_tool(tool, tool_input)     # ACT
        steps.append(Step(thought, tool, tool_input, observation))
        scratchpad += f"Thought: {thought}\nAction: {tool}\nAction Input: {tool_input}\nObservation: {observation}\n"    # OBSERVE
    return Result("I could not finish within the step limit.", steps, "max_steps")
```

And the tool runner, which turns **every failure into text the model can read**:

```python
def _run_tool(self, name, raw_input):
    tool = self.tools.get(name)
    if tool is None:
        return f"error: there is no tool called '{name}'. Available tools: {', '.join(self.tools)}"
    try:
        out = tool.func(**json.loads(raw_input)) if raw_input.startswith("{") else tool.func(raw_input)
    except Exception as err:                               # a tool failure is an OBSERVATION, not a crash
        out = f"error: {type(err).__name__}: {err}"
    out = str(out)
    return out if len(out) <= self.max_obs_chars else out[: self.max_obs_chars] + f"... [truncated {len(out) - self.max_obs_chars} chars]"
```

Run it against a real model (`1.react_from_scratch.py`), on a question that needs two lookups and a calculation:

```python
agent = ReActAgent(llm, TOOLS, max_steps=6)
result = agent.run("If I buy 3 notebooks and 4 pens, what do I pay in total, and are there enough of each in stock?")
```

**Typical output:**

```text
[1] I need the price and stock of notebooks.
     search_catalog('notebook')
     [notebook] A notebook costs 120 rupees. 40 are in stock.
[2] Now the pens.
     search_catalog('pen')
     [pen] A pen costs 15 rupees. 200 are in stock.
[3] Add 3 notebooks and 4 pens.
     calculator('3 * 120 + 4 * 15')
     420
[4] Final Answer: You pay 420 rupees in total, and both items are in stock.

ANSWER : You pay 420 rupees in total, and both items are in stock.
STOPPED: final_answer after 3 tool calls
```

Three tool calls, four model calls (the last one wrote the answer). The model never did arithmetic itself, because the prompt said to use a tool.

## 4. The guards: test them with a model that misbehaves

You cannot wait for a real model to fail in exactly the right way, so test the safety code with a **fake model** (`fake_llm.py`) that fails on purpose:

```python
class FakeLLM:
    def __init__(self, replies, delay=0.0): ...
    def invoke(self, prompt, stop=None):
        time.sleep(self.delay)
        reply = self.replies(self.calls) if callable(self.replies) else self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return SimpleNamespace(content=reply)
```

```{raw} html
:file: ../diagrams/s22-guards.html
```

`3.loop_guards.py` runs six scenarios. **Real output**, one by one:

**1 · The same call again and again**

```text
[1] look it up
     search_catalog('notebook')
     [notebook] A notebook costs 120 rupees. 40 are in stock.
[2] repeated search_catalog('notebook'): stopping
--> stopped_because='repeated_action'  answer='I am repeating myself and stopped.'  tool_calls=1
```

A model that gets the same answer and asks the same question again will never finish. The `seen` set breaks the tie after the **second** identical call.

**2 · Always something new, never finishes** (`max_steps=4`)

```text
[1] try 0   calculator('0 + 1')   1
[2] try 1   calculator('1 + 1')   2
[3] try 2   calculator('2 + 1')   3
[4] try 3   calculator('3 + 1')   4
--> stopped_because='max_steps'  answer='I could not finish within the step limit.'  tool_calls=4
```

Repeat detection cannot catch this: every call is *different*. Only the **step limit** can. You need both.

**3 · A chatty reply with no format, then recovery**

```text
[1]  format error: I could not find 'Action:' and 'Action Input:' or 'Final Answer:' in my last reply. Reply again using the exact format.
[2] I should use a tool.
     calculator('3 * 120 + 4 * 15')
     420
[3] Final Answer: 420 rupees
--> stopped_because='final_answer'  answer='420 rupees'  tool_calls=1
```

The parse error did **not** crash the agent. It went into the scratchpad as an observation, so the model **saw** that it broke the format and corrected itself. This single
trick (feed the error back) is the heart of reliable agents ([Session 23](23-failure-recovery.md)).

**4 · An unknown tool, then a tool error, then success**

```text
[1] check the weather
     weather('Chennai')
     error: there is no tool called 'weather'. Available tools: calculator, search_catalog
[2] add
     calculator('four hundred plus one')
     error: ValueError: only digits and + - * / ( ) are allowed
[3] add numbers
     calculator('400 + 1')
     401
[4] Final Answer: 401
--> stopped_because='final_answer'  answer='401'  tool_calls=3
```

Two different failures, both turned into readable text. The first lists the **valid** tool names, the second says what is allowed. Each tells the model **how to fix the call**.

**5 · A tool returns 5,000 characters** (`max_obs_chars=60`)

```text
[1] dump it
     dump('all')
     xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx... [truncated 4940 chars]
```

Without the cap, one big result would fill the scratchpad and every later call would pay for it again.

**6 · A slow model** (`timeout_s=0.25`)

```text
[3] still thinking   calculator('2 + 1')   3
--> stopped_because='timeout'  answer='I ran out of time.'  tool_calls=3
```

```{raw} html
:file: ../diagrams/s22-stop.html
```

Every run ends with a `stopped_because` value. **Log it.** If the share of `max_steps` and `repeated_action` rises after a prompt change, you broke something.

## 5. The same agent with LangChain

You rarely write this loop for production. Libraries give it to you. `4.langchain_agent.py` builds the same agent with `create_agent`, which uses the model's **native tool calling**
(no text parsing) and runs on LangGraph:

```python
agent = create_agent(llm, [calc, catalog], system_prompt="Answer using the tools. Never guess a fact or a number.")

for event in agent.stream({"messages": [{"role": "user", "content": question}]},
                          {"recursion_limit": 12},                    # <- the max-steps guard
                          stream_mode="updates"):
    ...
```

**Typical output:**

```text
[model] model asks for: [('catalog', {'query': 'notebook'})]
[tools] observation  : [notebook] A notebook costs 120 rupees. 40 are in stock.
[model] model asks for: [('catalog', {'query': 'pen'})]
[tools] observation  : [pen] A pen costs 15 rupees. 200 are in stock.
[model] model asks for: [('calc', {'expression': '3 * 120 + 4 * 15'})]
[tools] observation  : 420
[model] final answer : The total is 420 rupees, and both items are in stock.
```

Same loop: `model` is THINK, `tools` is ACT plus OBSERVE. `stream_mode="updates"` shows one event per turn of the loop, which is the easiest way to watch an agent live.

```{raw} html
:file: ../diagrams/s22-compare.html
```

What you get for free, and what you still own:

| | By hand (today) | `create_agent` |
|---|---|---|
| Parsing | your regex | the provider's `tool_calls` |
| Step limit | `max_steps` | `recursion_limit` (raises an error when exceeded) |
| Repeat detection | yes | **no**: add it yourself (middleware) |
| Timeout and budget | yes | **no**: add them yourself |
| Unknown tool, bad arguments | your `_run_tool` | handled and returned to the model as a tool message |
| Streaming | `verbose` prints | `stream_mode` |
| Memory, human approval | none | `checkpointer`, middleware ([Session 13](13-human-in-the-loop.md)) |

A framework removes boilerplate; it does **not** remove your responsibility for stop conditions, budgets and logging.

## 6. When to choose which style

| Choose | When |
|---|---|
| **Text ReAct by hand** | learning; a model without tool-calling support; small local models; full control of the format |
| **Native tool calling, your own loop** | you need custom guards, special logging, or an unusual state |
| **`create_agent` / LangGraph** | most production agents: streaming, memory, human approval, tracing come with it |

## Common mistakes

- **No stop sequence** (`Observation:`). The model invents tool results and answers without calling anything.
- **Parsing with a fragile regex and no fallback.** Real model output varies. Test with messy text and feed parse errors back.
- **Crashing on a tool exception.** Catch it and return the message as the observation.
- **Vague error messages** (`KeyError`). Say what was wrong and what is valid.
- **No repeat detection.** An agent that asks the same question forever costs money and never ends.
- **Only a repeat check, no step limit** (or the reverse). Scenarios 1 and 2 need different guards.
- **Unbounded observations.** Truncate, or summarise, long tool output.
- **Letting the model run code with `eval` on raw input.** Our calculator allows only digits and operators. Never `eval` model text without a strict filter, and prefer a sandbox ([Session 28](28-computer-use-browser-agents.md)).
- **Not logging `stopped_because`.** You cannot improve what you do not measure.
- **Believing the model's Observation.** Only your code writes observations.

## Try it yourself

1. Remove `stop=["\nObservation:"]` from the `llm.invoke` call. With a real model, what can happen, and which other line of the code still protects you?

   <details class="solution">
   <summary>Answer</summary>

   The model may continue past `Action Input:` and invent `Observation:` and a final answer in the same reply. The `text.split("\nObservation:")[0]` cut in `parse` still removes the invented part, so
   the agent still runs the real tool. Two layers of defence: ask the provider to stop, and do not trust the output anyway.

   </details>

2. Add a third tool `get_time` that returns the current time. Which two places in the code change?

   <details class="solution">
   <summary>Answer</summary>

   Only the list in `tools22.py`: write the function and add `Tool("get_time", "Return the current time. Input: ignored.", get_time)`. The prompt builds the tool list and the
   `[names]` automatically, and `_run_tool` finds it by name. No change to the agent is needed. That is the benefit of a registry.

   </details>

3. In `3.loop_guards.py` scenario 1, change the guard so it allows **one** repeat before stopping. Why might that be useful?

   <details class="solution">
   <summary>Answer</summary>

   Count repeats in a dict instead of a set, and stop when the count reaches 2. A repeat is sometimes legitimate (a transient error, or the model re-reading a result it
   misunderstood), so one retry is kinder. Do not allow many: that defeats the guard.

   </details>

4. The agent should refuse to run a tool named in a **blocklist** (`delete_file`). Where do you add the check, and what should it return?

   <details class="solution">
   <summary>Answer</summary>

   Inside `_run_tool` before calling the function: `if name in BLOCKED: return "error: that tool is not allowed. Use one of: ..."`. Return it as an observation (not an exception) so the
   model can pick another way. Better still, never put dangerous tools in the registry at all.

   </details>

5. With `create_agent`, you set `recursion_limit=3` and ask the three-tool question. What happens?

   <details class="solution">
   <summary>Answer</summary>

   LangGraph raises `GraphRecursionError` after 3 graph steps, because each model turn and each tool turn counts. (A "step" in LangGraph is one node execution, so 3 means about one
   tool round.) Catch the exception and return a friendly "could not finish" message, plus whatever was gathered so far.

   </details>

6. How would you stop a run that costs more than a set number of tokens?

   <details class="solution">
   <summary>Answer</summary>

   Add up `reply.usage_metadata["total_tokens"]` after each model call (see [Session 14](14-context-management.md)) and return `Result(..., "budget")` when the total passes your limit.
   Our `budget_chars` guard is a cheaper proxy: the scratchpad's length grows with every step.

   </details>

7. Why does the scratchpad store `Thought: ...` lines at all, if only the Action and Observation drive the tools?

   <details class="solution">
   <summary>Answer</summary>

   The thoughts are the model's **own reasoning** from earlier steps. Seeing them helps it stay consistent ("I already have the Java hours, now I need Go"), and they make the run readable
   for you when you debug. If you drop them, quality and traceability both suffer.

   </details>

## Full source

<details class="source"><summary>react_agent.py</summary>

```{literalinclude} ../code/22-react-from-scratch/react_agent.py
:language: python
```

</details>

<details class="source"><summary>tools22.py</summary>

```{literalinclude} ../code/22-react-from-scratch/tools22.py
:language: python
```

</details>

<details class="source"><summary>1.react_from_scratch.py</summary>

```{literalinclude} ../code/22-react-from-scratch/1.react_from_scratch.py
:language: python
```

</details>

<details class="source"><summary>2.parser_tests.py</summary>

```{literalinclude} ../code/22-react-from-scratch/2.parser_tests.py
:language: python
```

</details>

<details class="source"><summary>3.loop_guards.py</summary>

```{literalinclude} ../code/22-react-from-scratch/3.loop_guards.py
:language: python
```

</details>

<details class="source"><summary>fake_llm.py</summary>

```{literalinclude} ../code/22-react-from-scratch/fake_llm.py
:language: python
```

</details>

<details class="source"><summary>4.langchain_agent.py</summary>

```{literalinclude} ../code/22-react-from-scratch/4.langchain_agent.py
:language: python
```

</details>
