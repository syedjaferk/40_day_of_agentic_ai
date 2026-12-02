from common import QUESTION, llm

print("=== Single LLM call ===")
print(llm.invoke(QUESTION).content)
