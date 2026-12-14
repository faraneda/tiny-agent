"""Example of an LLM without memory and an LLM with a memory module"""

from tiny_agent import LLM, Memory, TinyAgent, Tools

agent_without_memory = LLM("gemma3:4b")

response_a1 = agent_without_memory.generate([{"role": "user", "content": "Hi! my name is Felipe."}])  # noqa: E501
print( "\nSTART:\n " + str(response_a1.content) + "\n --END\n ")

response_a2 = agent_without_memory.generate([{"role": "user", "content": "Hi! What is my name?"}])  # noqa: E501
print( "\nSTART:\n" + str(response_a2.content) + "\n--END\n")

agent_with_memory = TinyAgent(llm=LLM(model="gemma3:4b"), memory=Memory(), tools=Tools())  # noqa: E501

response_b1 = agent_with_memory.run("Hi! my name is Felipe.")
print( "\nSTART:\n" + response_b1 + "\n--END\n")

response_b2 = agent_with_memory.run("Hi! What is my name?")
print( "\nSTART:\n" + response_b2 + "\n--END\n")
