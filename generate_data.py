import pandas as pd
import random
import os

random.seed(42)

os.makedirs("data", exist_ok=True)

# 1. Business knowledge base
knowledge_base = {
    "HR": {
        "request paid time off": "Submit a PTO request through Workday.",
        "check vacation balance": "Check your leave balance in Workday.",
        "report sick leave": "Notify your manager and update Workday.",
        "update health benefits": "Visit the employee benefits portal.",
        "apply for parental leave": "Contact HR to review eligibility.",
        "change my home address": "Update your employee profile.",
        "request remote work": "Submit a request to your manager.",
        "review my performance": "Access the performance management portal.",
        "request a salary review": "Discuss compensation with your manager.",
        "report workplace harassment": "Contact HR or the ethics hotline.",
        "complete employee onboarding": "Follow the onboarding checklist.",
        "access my pay stub": "Visit the payroll portal.",
        "request employment verification": "Contact HR operations.",
        "enroll in retirement benefits": "Visit the retirement benefits portal.",
        "request professional training": "Submit a learning request.",
        "update emergency contacts": "Edit your employee profile.",
        "transfer to another department": "Contact your manager and HR.",
        "carry over unused vacation": "Review the annual PTO policy.",
        "request workplace accommodation": "Contact the HR accommodations team.",
        "change my work schedule": "Discuss scheduling with your manager."
    },

    "Finance": {
        "submit business expenses": "Upload receipts to the expense portal.",
        "request travel reimbursement": "Submit a travel expense report.",
        "approve an invoice": "Follow the invoice approval workflow.",
        "review the department budget": "Access the financial reporting portal.",
        "request a purchase order": "Submit a procurement request.",
        "reconcile financial transactions": "Review transactions in the ledger.",
        "report a duplicate payment": "Contact accounts payable.",
        "calculate operating expenses": "Aggregate relevant operating costs.",
        "request a corporate credit card": "Submit a finance approval request.",
        "check vendor payment status": "Review the accounts payable system.",
        "submit a tax document": "Contact the corporate tax team.",
        "request a customer refund": "Follow the refund approval policy.",
        "calculate profit margins": "Divide profit by revenue.",
        "forecast quarterly revenue": "Use historical revenue and forecasts.",
        "review cash flow": "Access the cash flow statement.",
        "update vendor banking information": "Follow vendor verification procedures.",
        "report an accounting discrepancy": "Notify the accounting team.",
        "check the travel allowance": "Review the corporate travel policy.",
        "request budget approval": "Submit a budget approval request.",
        "close the monthly accounts": "Follow the month-end closing checklist."
    },

    "Marketing": {
        "generate qualified leads": "Use targeted lead generation campaigns.",
        "improve sales conversion": "Analyze and optimize the sales funnel.",
        "measure campaign performance": "Review campaign KPIs.",
        "segment customers": "Group customers by relevant characteristics.",
        "calculate campaign ROI": "Compare campaign returns with costs.",
        "prioritize sales leads": "Apply a lead scoring model.",
        "launch a digital campaign": "Define the audience and campaign goals.",
        "measure customer retention": "Calculate retention over time.",
        "analyze customer churn": "Identify patterns in customer attrition.",
        "optimize advertising spend": "Compare channel-level performance.",
        "measure brand awareness": "Review surveys and engagement metrics.",
        "create a customer persona": "Analyze customer characteristics.",
        "evaluate email performance": "Review open and click-through rates.",
        "forecast sales demand": "Use historical sales and market data.",
        "improve customer engagement": "Analyze customer interactions.",
        "measure acquisition costs": "Divide acquisition spend by new customers.",
        "design an A/B test": "Define variants and evaluation metrics.",
        "analyze website traffic": "Review web analytics data.",
        "identify cross-selling opportunities": "Analyze customer purchase patterns.",
        "evaluate marketing channels": "Compare channel costs and outcomes."
    }
}

# 2. Diverse question templates
templates = [
    "How do I {}?",
    "How can I {}?",
    "What is the best way to {}?",
    "What steps should I follow to {}?",
    "Can you explain how to {}?",
    "Where can I find information on how to {}?",
    "Who can help me {}?",
    "What is the process to {}?",
    "Is there a standard procedure to {}?",
    "I need assistance to {}.",
    "Could someone show me how to {}?",
    "What should I know before I {}?",
    "Is approval required before I {}?",
    "Where should I go if I need to {}?",
    "What resources are available to help me {}?",
    "I am trying to {}. Can you help?",
    "What system should I use to {}?",
    "Can you provide instructions to {}?",
    "What is the recommended approach to {}?",
    "I am not sure how to {}.",
    "Who should I contact to {}?",
    "Could you clarify the procedure to {}?",
    "What information do I need to {}?",
    "Are there guidelines on how to {}?",
    "Please explain how employees can {}."
]

# 3. Generate unique candidate questions
candidates = []

for label, topics in knowledge_base.items():
    for topic, answer in topics.items():
        for template in templates:

            candidates.append({
                "question": template.format(topic),
                "answer": answer,
                "label": label,
                "intent": topic
            })

# 4. Select 900 unique English questions
rows = random.sample(candidates, 900)

# 5. Generate 50 multilingual questions
multilingual_topics = [
    ("¿Cómo solicito vacaciones?", "HR",
     "Submit a PTO request through Workday."),
    ("¿Cómo presento mis gastos?", "Finance",
     "Upload receipts to the expense portal."),
    ("¿Cómo genero clientes potenciales?", "Marketing",
     "Use targeted lead generation campaigns."),
    ("Comment demander des congés ?", "HR",
     "Submit a PTO request through Workday."),
    ("Comment soumettre mes dépenses ?", "Finance",
     "Upload receipts to the expense portal."),
    ("Comment améliorer les ventes ?", "Marketing",
     "Analyze and optimize the sales funnel."),
    ("Wie beantrage ich Urlaub?", "HR",
     "Submit a PTO request through Workday."),
    ("Wie reiche ich Reisekosten ein?", "Finance",
     "Submit a travel expense report."),
    ("Wie kann ich mehr Kunden gewinnen?", "Marketing",
     "Use targeted lead generation campaigns."),
    ("Como solicito férias?", "HR",
     "Submit a PTO request through Workday.")
]

contexts = [
    "",
    " (HR portal)",
    " (Employee support)",
    " (Internal request)",
    " (Help desk)"
]

for question, label, answer in multilingual_topics:
    for context in contexts:
        rows.append({
            "question": question + context,
            "answer": answer,
            "label": label
        })

# 6. Inject 50 exact duplicate records
duplicates = random.sample(rows, 50)

rows.extend([row.copy() for row in duplicates])

df = pd.DataFrame(rows)

# 7. Inject missing values
for column in ["question", "answer", "label"]:
    indices = random.sample(list(df.index), 15)
    df.loc[indices, column] = None

# 8. Inject conflicting answers
conflict_indices = random.sample(
    list(range(950, 1000)), 10
)

df.loc[conflict_indices, "answer"] = (
    "Please contact your department for assistance."
)

# 9. Inject inconsistent labels
labels = ["HR", "Finance", "Marketing"]

label_indices = random.sample(
    list(range(950, 1000)), 15
)

for idx in label_indices:
    current_label = df.loc[idx, "label"]

    alternatives = [
        label for label in labels
        if label != current_label
    ]

    df.loc[idx, "label"] = random.choice(alternatives)

# 10. Shuffle and assign unique IDs
df = df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

df.insert(0, "id", range(1, len(df) + 1))

# 11. Save dataset
df.to_csv("data/employee_qa.csv", index=False)

# 12. Data quality summary
print("Dataset generated successfully!")
print("Dataset shape:", df.shape)

print("\nLabel distribution:")
print(df["label"].value_counts(dropna=False))

print("\nMissing values:")
print(df.isna().sum())

print("\nExact duplicate rows:")
print(df.drop(columns=["id"]).duplicated().sum())

print("\nUnique questions:")
print(df["question"].nunique())

print("\nSample records:")
print(df.head(10).to_string(index=False))