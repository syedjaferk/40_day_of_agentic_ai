"""Six ways an agent loop can go wrong, and the guard that catches each. A fake model misbehaves on purpose."""

from fake_llm import FakeLLM
from react_agent import ReActAgent, Tool
from tools import TOOLS


def run(title, llm, tools=TOOLS, **kw):
    print(f"\n=== {title}")
    result = ReActAgent(llm, tools, **kw).run("anything")
    print(
        f"--> stopped_because={result.stopped_because!r}  answer={result.answer!r}  tool_calls={len(result.steps)}"
    )


run(
    "1. The same call again and again",
    FakeLLM(["Thought: look it up\nAction: search_catalog\nAction Input: notebook"]),
)

run(
    "2. Always something new, never finishes (max_steps=4)",
    FakeLLM(lambda i: f"Thought: try {i}\nAction: calculator\nAction Input: {i} + 1"),
    max_steps=4,
)

run(
    "3. Chatty reply with no format, then it recovers",
    FakeLLM(
        [
            "Sure! It is about four hundred rupees.",
            "Thought: I should use a tool.\nAction: calculator\nAction Input: 3 * 120 + 4 * 15",
            "Thought: I now know the answer\nFinal Answer: 420 rupees",
        ]
    ),
)

run(
    "4. Unknown tool, then a tool error, then success",
    FakeLLM(
        [
            "Thought: check the weather\nAction: weather\nAction Input: Chennai",
            "Thought: add\nAction: calculator\nAction Input: four hundred plus one",
            "Thought: add numbers\nAction: calculator\nAction Input: 400 + 1",
            "Thought: done\nFinal Answer: 401",
        ]
    ),
)

big = Tool("dump", "Returns a huge text.", lambda q: "x" * 5000)
run(
    "5. A tool returns 5000 characters (max_obs_chars=60)",
    FakeLLM(
        [
            "Thought: dump it\nAction: dump\nAction Input: all",
            "Thought: done\nFinal Answer: ok",
        ]
    ),
    tools=[big],
    max_obs_chars=60,
)

run(
    "6. A slow model (timeout_s=0.25)",
    FakeLLM(
        lambda i: f"Thought: still thinking\nAction: calculator\nAction Input: {i} + 1",
        delay=0.1,
    ),
    timeout_s=0.25,
    max_steps=20,
)
