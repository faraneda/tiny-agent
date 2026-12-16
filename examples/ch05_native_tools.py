"""Native tool calling with Gemma 4"""

from tiny_agent import LLM, Memory, NativeTools, TinyAgent, get_weather, multiply

llm = LLM(model="gemma4:e2b")

tools = NativeTools()
tools.add_tool("multiply", multiply)
tools.add_tool("get_weather", get_weather)

agent = TinyAgent(llm=llm, memory=Memory(), tools=tools)

print(agent.run("What is 5.1 times 7.3?"))
print(agent.run("Hi! Tell me something about flamingos in two sentences."))
print(agent.memory.get_messages())
print(agent.trajectory.runs)
