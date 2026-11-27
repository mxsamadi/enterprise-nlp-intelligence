import pandas as pd
import re
import unicodedata
from langdetect import detect, DetectorFactory, LangDetectException

# Ensure reproducibility
DetectorFactory.seed = 42

df = pd.read_csv("data/employee_qa.csv")

# 1. Language detection
def detect_language(text):
    if pd.isna(text) or not str(text).strip():
        return "unknown"

    try:
        return detect(text)
    except LangDetectException:
        return "unknown"


df["language"] = df["question"].apply(detect_language)

print("\n--- Language Distribution ---")
print(df["language"].value_counts())

# 2. Text cleaning
def clean_text(text):
    if pd.isna(text):
        return ""

    # Normalize Unicode characters
    text = unicodedata.normalize("NFKC", text)

    # Convert to lowercase
    text = text.lower()

    # Remove conversational prefixes
    text = re.sub(
        r"^(please tell me|i would like to know|"
        r"could you explain|i have a question|"
        r"quick question):\s*",
        "",
        text
    )

    # Remove punctuation
    text = re.sub(r"[^\w\s]", " ", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


df["clean_question"] = df["question"].apply(clean_text)

# 3. Tokenization
df["tokens"] = df["clean_question"].str.split()

# 4. Compare original and cleaned questions
print("\n--- Preprocessing Examples ---")

print(df[
    ["question", "clean_question", "language"]
].head(10).to_string(index=False))

# 5. Identify normalized duplicates
valid = df[df["clean_question"] != ""]

print("\n--- Duplicate Analysis ---")
print("Original unique questions:",
      df["question"].nunique())

print("Cleaned unique questions:",
      valid["clean_question"].nunique())

print("Normalized duplicate questions:",
      valid["clean_question"].duplicated().sum())

# 6. Save processed dataset
df.to_csv("data/processed_qa.csv", index=False)

print("\nProcessed dataset saved successfully!")