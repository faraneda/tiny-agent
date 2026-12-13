"""Example of trimming in short-term memory."""

from tiny_agent import LLM, TinyAgent, TrimmingMemory

llm = LLM(model="gemma3:4b")

memory = TrimmingMemory()
agent = TinyAgent(llm=llm, memory=memory)

response_1 = agent.run("Hi! I'm reading 'An Illustrated Guide to AI Agents'.")
response_2 = agent.run("There are many flamingos in this book, why?")
response_3 = agent.run("What is 1+1?")
response_4 = agent.run("What is 2+2?")

print(agent.memory.get_messages())
print(agent.trajectory.runs)
