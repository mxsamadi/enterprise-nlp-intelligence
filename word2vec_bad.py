import pandas as pd
import numpy as np
from gensim.models import Word2Vec
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/employee_qa.csv")

sentences = df["question"].tolist()

model = Word2Vec(
    sentences=sentences,
    vector_size=300,
    window=10,
    min_count=5,
    workers=8,
    epochs=200
)

def get_embedding(question):

    words = question.split()

    vectors = [model.wv[word] for word in words]

    return np.mean(vectors, axis=0)


X = np.array([
    get_embedding(q)
    for q in df["question"]
])

y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2
)

model.save("word2vec.model")

print("Model is ready for production")