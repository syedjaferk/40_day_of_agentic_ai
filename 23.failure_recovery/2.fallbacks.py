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
