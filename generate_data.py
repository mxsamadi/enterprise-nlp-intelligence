import pandas as pd
import random
from pathlib import Path

random.seed(42)

# Base knowledge dataset
knowledge = {
    "HR": [
        ("How do I request PTO?", "Submit a request in Workday."),
        ("How can I request time off?", "Submit a request in Workday."),
        ("How do I check my PTO balance?", "Check your Workday profile."),
        ("Who approves my vacation?", "Your manager approves vacation requests."),
        ("Can I carry over unused PTO?", "Check the annual PTO policy."),
        ("How do I update my benefits?", "Visit the employee benefits portal."),
        ("How do I report sick leave?", "Notify your manager."),
        ("What is the parental leave policy?", "Review the HR policy portal.")
    ],
    "Finance": [
        ("How do I submit expenses?", "Use the expense management portal."),
        ("How can I get reimbursed?", "Submit an expense report."),
        ("Who approves my expenses?", "Your authorized manager approves expenses."),
        ("What is the travel budget?", "Review the corporate travel policy."),
        ("How do I submit an invoice?", "Upload it to the finance portal."),
        ("Can I expense a hotel?", "Follow the travel expense policy."),
        ("How do I request a refund?", "Contact the finance department."),
        ("What is the meal allowance?", "Check the expense policy.")
    ],
    "Marketing": [
        ("How do I generate leads?", "Use approved marketing campaigns."),
        ("How can I improve sales conversion?", "Analyze customer engagement."),
        ("How do I track campaign performance?", "Use the marketing dashboard."),
        ("What is customer segmentation?", "Grouping customers by shared characteristics."),
        ("How do I calculate campaign ROI?", "Compare campaign returns against costs."),
        ("How do I prioritize sales leads?", "Use the lead scoring model."),
        ("How do I launch a campaign?", "Use the campaign management platform."),
        ("How do I measure customer retention?", "Track repeat customer activity.")
    ]
}

prefixes = [
    "",
    "Please tell me: ",
    "I would like to know: ",
    "Could you explain: ",
    "I have a question: ",
    "Quick question: "
]

records = []

# Generate 900 English records
for _ in range(900):
    label = random.choices(
        ["HR", "Finance", "Marketing"],
        weights=[0.45, 0.35, 0.20]
    )[0]

    question, answer = random.choice(knowledge[label])

    records.append({
        "question": random.choice(prefixes) + question,
        "answer": answer,
        "label": label
    })

# Add multilingual records
multilingual = [
    ("¿Cómo solicito vacaciones?", "Submit a request in Workday.", "HR"),
    ("¿Cómo presento mis gastos?", "Use the expense portal.", "Finance"),
    ("¿Cómo genero clientes potenciales?", "Use marketing campaigns.", "Marketing"),
    ("Comment demander des congés ?", "Submit a request in Workday.", "HR"),
    ("Comment soumettre mes dépenses ?", "Use the expense portal.", "Finance"),
    ("Comment améliorer les ventes ?", "Analyze customer engagement.", "Marketing")
]

for _ in range(50):
    question, answer, label = random.choice(multilingual)

    records.append({
        "question": question,
        "answer": answer,
        "label": label
    })

# Add 50 exact duplicates
records.extend(
    random.choices(records, k=50)
)

df = pd.DataFrame(records)

# Introduce missing values
for column in ["question", "answer", "label"]:
    indices = random.sample(range(len(df)), 15)
    df.loc[indices, column] = None

# Introduce incorrect labels
for idx in random.sample(range(len(df)), 20):
    df.loc[idx, "label"] = random.choice(
        ["HR", "Finance", "Marketing"]
    )

# Introduce conflicting answers
for idx in random.sample(range(len(df)), 10):
    df.loc[idx, "answer"] = "Contact your department directly."

# Shuffle dataset
df = df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# Add unique record ID
df.insert(0, "id", range(1, len(df) + 1))

# Save dataset
Path("data").mkdir(exist_ok=True)

df.to_csv("data/employee_qa.csv", index=False)

print("Dataset generated successfully!")
print("Dataset shape:", df.shape)
print(df.head(10))