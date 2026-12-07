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
