"""Example of Summarization in short-term memory."""

from tiny_agent import LLM, SummarizationMemory, TinyAgent, Tools

llm = LLM(model="gemma3:4b")

memory = SummarizationMemory(llm=llm)
agent = TinyAgent(llm=llm, memory=memory, tools=Tools())

response = agent.run("Hi, my name is Sarah. Why are flamingos pink?")
print(response)

print(agent.memory.get_messages())

response = agent.run("Tell me about yourself.")
response = agent.run("What is your favorite color?")
response = agent.run("Are you fully autonomous?")

print(agent.memory.get_messages())
print(agent.trajectory.runs)
