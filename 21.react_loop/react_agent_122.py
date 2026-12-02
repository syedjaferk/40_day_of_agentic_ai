"""A ReAct agent in about 120 lines, with no framework. The model writes Thought / Action / Action Input,
our code runs the tool and writes the Observation, and the loop repeats until a Final Answer or a stop condition."""

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field

PROMPT = """Answer the question as well as you can. You may use these tools:

{tools}

Use EXACTLY this format:

Thought: what you are thinking, and what you need next
Action: the tool name, one of [{names}]
Action Input: the input for the tool (plain text, or a JSON object)
Observation: (the tool result will appear here. Never write this line yourself)
... (Thought / Action / Action Input / Observation can repeat)
Thought: I now know the answer
Final Answer: the answer to the original question

Rules: never guess facts or numbers, use a tool. If a tool returns an error, read it and try again differently.

Question: {question}
{scratchpad}"""


@dataclass
class Tool:
    name: str
    description: str
    func: Callable[..., str]


@dataclass
class Step:
    thought: str
    action: str
    action_input: str
    observation: str


@dataclass
class Result:
    answer: str
    steps: list[Step] = field(default_factory=list)
    stopped_because: str = (
        "final_answer"  # final_answer | max_steps | repeated_action | timeout | budget
    )


class ParseError(Exception):
    pass


FINAL = re.compile(r"Final Answer:\s*(.*)", re.DOTALL)
ACTION = re.compile(r"Action:\s*(.+?)\s*\n\s*Action Input:\s*(.*)", re.DOTALL)
THOUGHT = re.compile(r"Thought:\s*(.*?)(?=\n\s*(?:Action:|Final Answer:)|$)", re.DOTALL)


def parse(text: str):
    """Return ('final', answer) or ('action', thought, tool, input). Raise ParseError if neither."""
    text = text.split("\nObservation:")[
        0
    ]  # the model must not invent observations: cut them off
    act = ACTION.search(text)
    fin = FINAL.search(text)
    if fin and (not act or fin.start() < act.start()):
        return "final", fin.group(1).strip()
    if act:
        thought = THOUGHT.search(text)
        return (
            "action",
            (thought.group(1).strip() if thought else ""),
            act.group(1).strip(),
            act.group(2).strip().split("\n")[0].strip(),
        )
    raise ParseError(
        "I could not find 'Action:' and 'Action Input:' or 'Final Answer:' in my last reply."
    )


class ReActAgent:
    def __init__(
        self,
        llm,
        tools: list[Tool],
        max_steps=8,
        timeout_s=60,
        budget_chars=12_000,
        max_obs_chars=800,
        verbose=True,
    ):
        self.llm, self.tools = llm, {t.name: t for t in tools}
        (
            self.max_steps,
            self.timeout_s,
            self.budget_chars,
            self.max_obs_chars,
            self.verbose,
        ) = max_steps, timeout_s, budget_chars, max_obs_chars, verbose

    def _prompt(self, question, scratchpad):
        tool_text = "\n".join(
            f"- {t.name}: {t.description}" for t in self.tools.values()
        )
        return PROMPT.format(
            tools=tool_text,
            names=", ".join(self.tools),
            question=question,
            scratchpad=scratchpad,
        )

    def _run_tool(self, name, raw_input) -> str:
        tool = self.tools.get(name)
        if tool is None:
            return f"error: there is no tool called '{name}'. Available tools: {', '.join(self.tools)}"
        try:
            if raw_input.startswith("{"):
                out = tool.func(**json.loads(raw_input))
            else:
                out = tool.func(raw_input)
        except Exception as err:  # a tool failure is an OBSERVATION, not a crash
            out = f"error: {type(err).__name__}: {err}"
        out = str(out)
        return (
            out
            if len(out) <= self.max_obs_chars
            else out[: self.max_obs_chars]
            + f"... [truncated {len(out) - self.max_obs_chars} chars]"
        )

    def run(self, question: str) -> Result:
        steps, scratchpad, seen, started = [], "", set(), time.time()
        for n in range(1, self.max_steps + 1):
            if time.time() - started > self.timeout_s:
                return Result("I ran out of time.", steps, "timeout")
            if len(scratchpad) > self.budget_chars:
                return Result("I used up my working-memory budget.", steps, "budget")

            reply = self.llm.invoke(
                self._prompt(question, scratchpad), stop=["\nObservation:"]
            )

            text = getattr(reply, "content", reply)
            print(f"Reply is -> {text}")
            input("Press Enter")
            try:
                kind, *rest = parse(text)
            except ParseError as err:  # self-correction: tell the model what was wrong
                observation = f"format error: {err} Reply again using the exact format."
                scratchpad += f"{text.strip()}\nObservation: {observation}\n"
                if self.verbose:
                    print(f"[{n}]  {observation}")
                continue

            if kind == "final":
                if self.verbose:
                    print(f"[{n}] Final Answer: {rest[0]}")
                return Result(rest[0], steps, "final_answer")

            thought, tool, tool_input = rest
            key = (tool, tool_input)
            if key in seen:  # the same call again: the agent is stuck
                if self.verbose:
                    print(f"[{n}] repeated {tool}({tool_input!r}): stopping")
                return Result(
                    "I am repeating myself and stopped.", steps, "repeated_action"
                )
            seen.add(key)

            observation = self._run_tool(tool, tool_input)
            steps.append(Step(thought, tool, tool_input, observation))
            scratchpad += f"Thought: {thought}\nAction: {tool}\nAction Input: {tool_input}\nObservation: {observation}\n"
            if self.verbose:
                print(
                    f"[{n}] {thought}\n     {tool}({tool_input!r})\n     {observation}"
                )
        return Result("I could not finish within the step limit.", steps, "max_steps")
