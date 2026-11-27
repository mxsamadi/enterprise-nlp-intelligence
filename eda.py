import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

df = pd.read_csv("data/employee_qa.csv")

# 1. Dataset overview
print("\n--- Dataset Overview ---")
print("Shape:", df.shape)
print(df.info())

# 2. Missing values
print("\n--- Missing Values ---")
print(df.isna().sum())

print("\n--- Missing Value Percentages ---")
print(df.isna().mean() * 100)

# 3. Exact duplicates (excluding unique ID)
print("\n--- Exact Duplicates ---")

duplicates = df.duplicated(
    subset=["question", "answer", "label"]
)

print("Exact duplicates:", duplicates.sum())

# 4. Duplicate questions
print("\n--- Duplicate Questions ---")

print(
    df["question"].dropna().duplicated().sum()
)

# 5. Label distribution
print("\n--- Label Distribution ---")
print(df["label"].value_counts(dropna=False))

print("\n--- Label Percentages ---")
print(df["label"].value_counts(
    normalize=True,
    dropna=False
) * 100)

# 6. Question and answer lengths
df["question_length"] = (
    df["question"].str.split().str.len()
)

df["answer_length"] = (
    df["answer"].str.split().str.len()
)

print("\n--- Text Length Statistics ---")
print(df[
    ["question_length", "answer_length"]
].describe())

# 7. Questions with conflicting answers
print("\n--- Conflicting Answers ---")

answer_conflicts = (
    df.groupby("question")["answer"]
    .nunique()
)

answer_conflicts = answer_conflicts[
    answer_conflicts > 1
]

print("Number of conflicting questions:",
      len(answer_conflicts))

print(answer_conflicts.head(10))

# 8. Questions with inconsistent labels
print("\n--- Inconsistent Labels ---")

label_conflicts = (
    df.groupby("question")["label"]
    .nunique()
)

label_conflicts = label_conflicts[
    label_conflicts > 1
]

print("Number of inconsistent questions:",
      len(label_conflicts))

print(label_conflicts.head(10))

# 9. Most frequent questions
print("\n--- Most Frequent Questions ---")
print(df["question"].value_counts().head(10))

# 10. Visualize label distribution
df["label"].value_counts().plot(
    kind="bar",
    title="Question Category Distribution"
)

plt.xlabel("Category")
plt.ylabel("Number of Questions")
plt.tight_layout()
plt.savefig("data/label_distribution.png")
plt.close()

print("Chart saved to data/label_distribution.png")
