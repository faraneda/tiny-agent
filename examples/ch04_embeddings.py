"""Example of Embeddings"""

from tiny_agent import EmbeddingModel

print(EmbeddingModel(model="embeddinggemma").embed("Dolphins are amazing!")[:8])
