"""Example of tool definition and tool usage. (without native tool calling, Gemma3)"""

from tiny_agent import LLM, Memory, TinyAgent, Tools, get_weather, multiply

llm = LLM("gemma3:4b")

tools = Tools()
tools.add_tool("multiply", multiply, "Multiplies two numbers: multiply(a: str, b: str)")
tools.add_tool("get_weather", get_weather, "Gets weather: get_weather(location: str)")

memory = Memory()

agent = TinyAgent(llm=llm, memory=memory, tools=tools)

agent.run("What is 5.1 times 7.3?")

print(agent.memory.get_messages())
