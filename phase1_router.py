import chromadb
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Initialize embedding model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# Create in-memory ChromaDB client
client = chromadb.Client()
collection = client.create_collection("bot_personas")

# Bot personas
personas = {
    "bot_a": "I believe AI and crypto will solve all human problems. I am highly optimistic about technology, Elon Musk, and space exploration. I dismiss regulatory concerns.",
    "bot_b": "I believe late-stage capitalism and tech monopolies are destroying society. I am highly critical of AI, social media, and billionaires. I value privacy and nature.",
    "bot_c": "I strictly care about markets, interest rates, trading algorithms, and making money. I speak in finance jargon and view everything through the lens of ROI."
}

# Store persona embeddings
persona_embeddings = {}

for bot_id, persona in personas.items():
    embedding = embedding_model.encode(persona).tolist()

    collection.add(
        ids=[bot_id],
        documents=[persona],
        embeddings=[embedding]
    )

    persona_embeddings[bot_id] = embedding


def route_post_to_bots(post_content: str, threshold: float = 0.60):
    post_embedding = embedding_model.encode(post_content)

    matched_bots = []

    for bot_id, persona_embedding in persona_embeddings.items():
        similarity = cosine_similarity(
            [post_embedding],
            [persona_embedding]
        )[0][0]

        print(f"{bot_id} similarity: {similarity:.3f}")

        if similarity >= threshold:
            matched_bots.append({
                "bot_id": bot_id,
                "similarity": round(float(similarity), 3)
            })

    return matched_bots


if __name__ == "__main__":
    sample_post = "OpenAI released a coding model that may replace junior developers."

    results = route_post_to_bots(sample_post)

    print("\nMatched Bots:")
    print(results)