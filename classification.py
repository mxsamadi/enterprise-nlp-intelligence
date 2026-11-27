import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score
)
from gensim.models import Word2Vec

# 1. Load and clean data
df = pd.read_csv("data/processed_qa.csv")

df = df.dropna(
    subset=["clean_question", "label", "intent"]
)

df = df[df["language"] == "en"]

# Exclude ambiguous labels rather than
# arbitrarily resolving conflicting records
label_counts = (
    df.groupby("clean_question")["label"]
    .transform("nunique")
)

df = df[label_counts == 1].copy()

# Remove normalized duplicates
df = df.drop_duplicates(
    subset=["clean_question"]
).copy()

# Group questions by underlying business intent
df["group"] = df["intent"]

# 2. Split by intent group
groups = (
    df.groupby("group")["label"]
    .agg(lambda x: x.value_counts().index[0])
    .reset_index()
)

train_groups, test_groups = train_test_split(
    groups["group"],
    test_size=0.30,
    random_state=42,
    stratify=groups["label"]
)

train = df[df["group"].isin(train_groups)]
test = df[df["group"].isin(test_groups)]

X_train = train["clean_question"]
X_test = test["clean_question"]

y_train = train["label"]
y_test = test["label"]

# Verify no intent leakage
overlap = set(train["group"]) & set(test["group"])

assert len(overlap) == 0

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Training intents:", train["group"].nunique())
print("Testing intents:", test["group"].nunique())
print("Overlapping intents:", len(overlap))

# 3. Evaluation function
results = []

def evaluate(name, y_pred):

    accuracy = accuracy_score(y_test, y_pred)

    macro_f1 = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    results.append({
        "model": name,
        "accuracy": accuracy,
        "macro_f1": macro_f1
    })

    print(f"\n--- {name} ---")
    print("Accuracy:", round(accuracy, 3))
    print("Macro F1:", round(macro_f1, 3))

    print(classification_report(
        y_test,
        y_pred,
        zero_division=0
    ))


# 4. Baseline TF-IDF model
baseline = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

baseline.fit(X_train, y_train)

evaluate(
    "Baseline TF-IDF",
    baseline.predict(X_test)
)


# 5. Customized TF-IDF model
customized = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1
    )),
    ("classifier", LogisticRegression(
        C=0.5,
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ))
])

customized.fit(X_train, y_train)

evaluate(
    "Customized TF-IDF",
    customized.predict(X_test)
)


# 6. Word2Vec trained only on training data
sentences = [
    question.split()
    for question in X_train
]

w2v = Word2Vec(
    sentences=sentences,
    vector_size=50,
    window=3,
    min_count=1,
    sg=1,
    workers=1,
    epochs=100,
    seed=42
)

def get_embedding(text):

    vectors = [
        w2v.wv[word]
        for word in text.split()
        if word in w2v.wv
    ]

    if not vectors:
        return np.zeros(w2v.vector_size)

    return np.mean(vectors, axis=0)


X_train_w2v = np.array([
    get_embedding(q) for q in X_train
])

X_test_w2v = np.array([
    get_embedding(q) for q in X_test
])

w2v_classifier = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

w2v_classifier.fit(X_train_w2v, y_train)

evaluate(
    "Word2Vec",
    w2v_classifier.predict(X_test_w2v)
)


# 7. Compare model performance
results_df = pd.DataFrame(results)

print("\n--- Model Comparison ---")
print(results_df.to_string(index=False))

results_df.to_csv(
    "data/model_comparison.csv",
    index=False
)


# 8. Test new employee questions
new_questions = [
    "how can i take vacation",
    "how do i submit my travel expenses",
    "how can i improve customer conversion"
]

print("\n--- New Question Predictions ---")

predictions = customized.predict(new_questions)

probabilities = customized.predict_proba(
    new_questions
)

for question, label, probability in zip(
    new_questions,
    predictions,
    probabilities
):
    print(
        f"{question} -> {label} "
        f"(Probability: {max(probability):.3f})"
    )

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold
)

# Define the hyperparameter search space
param_grid = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__sublinear_tf": [True, False],
    "classifier__C": [0.1, 1, 10],
    "classifier__class_weight": [None, "balanced"]
}

# Group-aware cross-validation
cv = StratifiedGroupKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

# Hyperparameter optimization
grid_search = GridSearchCV(
    estimator=baseline,
    param_grid=param_grid,
    scoring="f1_macro",
    cv=cv,
    n_jobs=1,
    refit=True
)

grid_search.fit(
    X_train,
    y_train,
    groups=train["group"]
)

print("\n--- Hyperparameter Tuning ---")
print("Best parameters:", grid_search.best_params_)
print("Best CV Macro-F1:", grid_search.best_score_)

# Evaluate optimized model
best_model = grid_search.best_estimator_

evaluate(
    "Optimized TF-IDF",
    best_model.predict(X_test)
)

# Save updated model comparison
results_df = pd.DataFrame(results)

print("\n--- Final Model Comparison ---")
print(results_df.to_string(index=False))

results_df.to_csv(
    "data/model_comparison.csv",
    index=False
)