"""Example of cosine similarity"""

from tiny_agent import EmbeddingModel

embedding_model = EmbeddingModel(model="embeddinggemma")

# Create embeddings
embedding_a = embedding_model.embed("I love flamingos.")
embedding_b = embedding_model.embed("Dolphins use echolocation.")
embedding_c = embedding_model.embed("Flamingos are pink birds.")

# Calculate cosine similarity between A and B
dot_ab = sum(x * y for x, y in zip(embedding_a, embedding_b))
norm_a = sum(x * x for x in embedding_a) ** 0.5
norm_b = sum(x * x for x in embedding_b) ** 0.5
similarity_ab = dot_ab / (norm_a * norm_b)

# Calculate cosine similarity between A and C
dot_ac = sum(x * y for x, y in zip(embedding_a, embedding_c))
norm_c = sum(x * x for x in embedding_c) ** 0.5
similarity_ac = dot_ac / (norm_a * norm_c)

print("Similarity between 'I love flamingos.' and 'Dolphins use echolocation': " + str(similarity_ab))  # noqa: E501
print("Similarity between 'I love flamingos.' and 'Flamingos are pink birds': " + str(similarity_ac))  # noqa: E501
