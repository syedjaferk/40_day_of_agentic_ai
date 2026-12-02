"""Reflection loop: write code -> run tests -> feed failures back -> retry."""

from common import llm

TASK = """Write a Python function `is_valid_pincode(pin)` for Indian PIN codes.
Rules: exactly 6 digits, first digit is 1-9 (not 0), may be given as str or int,
and a single space after the 3rd digit is allowed (e.g. '600 001').
Return only the code in one ```python block."""

TESTS = [
    ("600001", True),
    ("600 001", True),
    (625001, True),
    ("060001", False),
    ("60001", False),
    ("6000011", False),
    ("60a001", False),
    ("600  001", False),
    ("", False),
]


def extract_code(text: str) -> str:
    if "```python" in text:
        return text.split("```python", 1)[1].split("```", 1)[0]
    return text


def run_tests(code: str) -> list[str]:
    """Return a list of failure messages (empty list = all passed).
    NOTE: exec() runs model-written code. Fine for a demo; use a sandbox in real systems."""
    ns: dict = {}
    try:
        exec(code, ns)  # noqa: S102
        fn = ns["is_valid_pincode"]
    except Exception as e:  # noqa: BLE001
        return [f"Code failed to load: {e}"]
    failures = []
    for inp, expected in TESTS:
        try:
            got = fn(inp)
        except Exception as e:  # noqa: BLE001
            got = f"raised {type(e).__name__}: {e}"
        if got != expected:
            failures.append(
                f"is_valid_pincode({inp!r}) returned {got!r}, expected {expected!r}"
            )
    return failures


def reflect_loop(max_rounds: int = 3) -> str:
    prompt = TASK
    code = ""
    for round_no in range(1, max_rounds + 1):
        code = extract_code(llm.invoke(prompt).content)
        failures = run_tests(code)
        print(
            f"\n--- Round {round_no}: {len(TESTS) - len(failures)}/{len(TESTS)} tests passed"
        )
        if not failures:
            return code
        for f in failures:
            print("   ✗", f)
        # REFLECTION: show the model its own code + concrete failures
        prompt = (
            f"{TASK}\n\nYour previous attempt:\n```python\n{code}\n```\n"
            "It failed these tests:\n- "
            + "\n- ".join(failures)
            + "\n\nFirst explain in 1-2 lines what was wrong, then give the fixed code."
        )
    print("Gave up after max rounds — returning best effort.")
    return code


if __name__ == "__main__":
    print(reflect_loop())
