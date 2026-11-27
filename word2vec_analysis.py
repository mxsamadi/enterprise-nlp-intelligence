import pandas as pd
import numpy as np
from gensim.models import Word2Vec
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("data/processed_qa.csv")

# Select English questions
df = df[df["language"] == "en"]

# Remove missing and duplicate questions
df = df.dropna(subset=["clean_question"])
df = df.drop_duplicates(subset=["clean_question"])
df = df.reset_index(drop=True)

# 1. Tokenization
sentences = [
    question.split()
    for question in df["clean_question"]
]

print("Number of training sentences:", len(sentences))

# 2. Train Word2Vec
model = Word2Vec(
    sentences=sentences,
    vector_size=50,
    window=3,
    min_count=1,
    sg=1,
    workers=1,
    epochs=100,
    seed=42
)

print("\n--- Model Information ---")
print("Vocabulary size:", len(model.wv))
print("Embedding dimensions:", model.vector_size)

# 3. Find similar words
print("\n--- Similar Words ---")

for word in ["pto", "expenses", "sales"]:

    if word in model.wv:
        print(f"\nWords similar to '{word}':")
        print(model.wv.most_similar(word, topn=5))

# 4. Convert a sentence into a vector
def sentence_vector(text):

    tokens = text.lower().split()

    vectors = [
        model.wv[word]
        for word in tokens
        if word in model.wv
    ]

    if not vectors:
        return np.zeros(model.vector_size)

    return np.mean(vectors, axis=0)

# 5. Generate question embeddings
question_vectors = np.array([
    sentence_vector(question)
    for question in df["clean_question"]
])

print("\n--- Question Embeddings ---")
print("Matrix shape:", question_vectors.shape)

# 6. Search for similar questions
def search_questions(query, top_k=5):

    query_vector = sentence_vector(query)

    if not np.any(query_vector):
        return pd.DataFrame(
            columns=["question", "similarity"]
        )

    scores = cosine_similarity(
        query_vector.reshape(1, -1),
        question_vectors
    ).flatten()

    indices = np.argsort(scores)[::-1][:top_k]

    results = df.iloc[indices][["question"]].copy()
    results["similarity"] = scores[indices]

    return results

# 7. Test question search
query = "how can i request paid time off"

print("\n--- Word2Vec Search ---")
print("Query:", query)
print(search_questions(query).to_string(index=False))

# 8. Save the trained model
model.save("data/word2vec.model")

print("\nWord2Vec model saved successfully!")