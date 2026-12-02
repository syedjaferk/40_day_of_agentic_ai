from common import QUESTION, llm

prompt = QUESTION + "\n\nThink step by step. Show each step, then the final answer."
print(llm.invoke(prompt).content)
