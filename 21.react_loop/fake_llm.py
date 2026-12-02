"""A scripted stand-in for a model, used to test the agent's SAFETY behaviour without spending tokens.
Real models misbehave only sometimes; this one misbehaves on purpose, every time."""
import time
from types import SimpleNamespace


class FakeLLM:
    def __init__(self, replies, delay=0.0):
        self.replies, self.delay, self.calls = replies, delay, 0

    def invoke(self, prompt, stop=None):
        time.sleep(self.delay)
        reply = self.replies(self.calls) if callable(self.replies) else self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return SimpleNamespace(content=reply)
