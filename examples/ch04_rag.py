"""Example of Long-term memory (RAG)"""

from tiny_agent import LLM, EmbeddingModel, RAGMemory, TinyAgent, Tools

docs = [
    "Sarah works as a marine biologist studying coral reefs.",
    "Sarah lives in Lisbon, Portugal.",
    "Sarah's favorite hobby is rock climbing.",
    "Sarah favorite animals are flamingos.",
    "Sarah speaks fluent Spanish and Portuguese.",
    "Ilse is a software engineer at a renewable energy startup.",
    "Ilse lives in Amsterdam, the Netherlands.",
    "Ilse plays the cello in a local string quartet.",
    "Ilse's favorite author is Brandon Sanderson.",
    "Ilse's favorite animals are dolphins.",
]

mem = RAGMemory(EmbeddingModel(model="embeddinggemma"), docs)
agent = TinyAgent(llm=LLM(model="gemma3:4b"), memory=mem, tools=Tools())

response = agent.run("What is Sarah's favorite animal?")
print(response)
