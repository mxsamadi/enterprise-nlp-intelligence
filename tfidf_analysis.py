import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("data/processed_qa.csv")

# Remove missing and normalized duplicate questions
df = df.dropna(subset=["clean_question"])

df = df.drop_duplicates(
    subset=["clean_question"]
).reset_index(drop=True)

questions = df["clean_question"].tolist()

# 1. Initialize TF-IDF
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=1,
    max_df=0.85,
    sublinear_tf=True,
    stop_words="english"
)

# 2. Convert questions into numerical vectors
tfidf_matrix = vectorizer.fit_transform(questions)

print("\n--- TF-IDF Matrix ---")
print("Matrix shape:", tfidf_matrix.shape)
print("Vocabulary size:", len(vectorizer.vocabulary_))

# 3. Display important words in a question
features = vectorizer.get_feature_names_out()

scores = tfidf_matrix[0].toarray().flatten()

top_indices = scores.argsort()[::-1][:5]

print("\n--- Important Terms ---")
print("Question:", questions[0])

for idx in top_indices:
    if scores[idx] > 0:
        print(features[idx], round(scores[idx], 3))

# 4. Calculate pairwise cosine similarity
similarity_matrix = cosine_similarity(tfidf_matrix)

# 5. Identify similar questions
print("\n--- Similar Question Pairs ---")

for i in range(len(questions)):
    for j in range(i + 1, len(questions)):

        score = similarity_matrix[i, j]

        if score >= 0.4:
            print(f"\nQuestion 1: {questions[i]}")
            print(f"Question 2: {questions[j]}")
            print(f"Similarity: {score:.3f}")

# 6. Search for similar questions
def search_questions(query, top_k=5):

    query_vector = vectorizer.transform([query])

    scores = cosine_similarity(
        query_vector,
        tfidf_matrix
    ).flatten()

    indices = np.argsort(scores)[::-1][:top_k]

    results = df.iloc[indices][
        ["question", "label"]
    ].copy()

    results["similarity"] = scores[indices]

    return results


# 7. Test search functionality
query = "how can i request paid time off"

print("\n--- Question Search ---")
print("Query:", query)

print(search_questions(query).to_string(index=False))