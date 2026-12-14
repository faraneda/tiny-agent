"""Example of tool definition and tool usage."""
import random

from tiny_agent import LLM, Memory, TinyAgent, Tools

llm = LLM("gemma3:4b")

def multiply(a: str, b: str) -> float:
    return float(a) * float(b)

def get_weather(location: str) -> str:
    temperature = random.randint(10, 30)
    status = random.choice(["Sunny", "Cloudy", "Rainy"])
    return f"Weather in {location}: {status}, {temperature}℃"

tools = Tools()
tools.add_tool("multiply", multiply, "Multiplies two numbers: multiply(a: str, b: str)")
tools.add_tool("get_weather", get_weather, "Gets weather: get_weather(location: str)")

memory = Memory()

agent = TinyAgent(llm=llm, memory=memory, tools=tools)

agent.run("What is 5.1 times 7.3?")

print(agent.memory.get_messages())
