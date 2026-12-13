"""Example of a minimal LLM call using one-shot + zero-shot"""

from tiny_agent import LLM

llm = LLM(model="gemma3:4b", temperature=1)

prompt_example = (
    "I saw 6 flamingos. 2 flew away. 1 hid behind a tree. "
    "How many can I see? Be concise."
)

query = (
    "I saw 9 penguins. 2 slid in the water and disappeared from sight "
    "while 4 waddled up from the shore. How many can I see?"
)


print(llm.generate([
    {"role": "user", "content": prompt_example},
    {"role": "assistant", "content": "3"},
    {"role": "user", "content": query},
]))

print(llm.generate([
    {"role": "user", "content": query + " Let's think step by step."}
]))
