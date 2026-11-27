# Enterprise NLP Question Intelligence

## Project Overview

An end-to-end NLP and machine learning project designed to analyze, understand, classify, and retrieve enterprise employee questions across HR, Finance, and Marketing.

The project demonstrates data quality assessment, multilingual text processing, NLP feature engineering, semantic similarity, model customization, hyperparameter optimization, and ML code review.

## Business Use Cases

- HR: PTO requests, employee benefits, and leave policies.
- Finance: Expense reimbursement, invoice processing, and travel policies.
- Marketing: Lead generation, customer segmentation, and campaign performance.

## Key Features

- Analysis of 1,000 synthetic enterprise Q&A records.
- Missing value and duplicate detection.
- Identification of conflicting answers and inconsistent labels.
- Multilingual language detection.
- Text normalization and tokenization.
- TF-IDF feature extraction and cosine similarity.
- Word2Vec embeddings and similarity search.
- Multiclass classification using Logistic Regression.
- Hyperparameter optimization using GridSearchCV.
- Group-aware splitting and cross-validation.
- AI-generated ML code review.

## Data Quality Findings

| Metric | Result |
|---|---:|
| Total records | 1,000 |
| Exact duplicate rows | 792 |
| Unique non-null question strings | 149 |
| Missing values per question, answer, and label column | 1.5% |
| Questions with conflicting answers | 8 |
| Questions with inconsistent labels | 13 |

These findings highlight the importance of data quality, label validation, data diversity, and leakage prevention before model development.

## Machine Learning Models

1. Baseline TF-IDF + Logistic Regression.
2. Customized TF-IDF + Logistic Regression.
3. Word2Vec + Logistic Regression.
4. Optimized TF-IDF using GridSearchCV.

Models are evaluated using accuracy, Macro-F1, precision, and recall.

Generated model comparison results are available in `data/model_comparison.csv`.

## Model Customization

The project explores:

- Unigrams and bigrams.
- Sublinear term frequency.
- Regularization strength.
- Class weighting.
- Word2Vec embedding dimensions.
- Context window size.
- Skip-gram architecture.
- Group-aware cross-validation.

## AI-Generated Code Review

The repository includes `word2vec_bad.py`, an intentionally flawed educational example demonstrating common ML implementation risks:

- Incorrect tokenization.
- Data leakage.
- Missing value handling.
- Out-of-vocabulary errors.
- Inconsistent preprocessing.
- Unjustified hyperparameters.
- Missing model evaluation.

This file is provided exclusively for code review practice and is not intended for execution or production use.

## Technology Stack

Python, Pandas, NumPy, Scikit-learn, Gensim, Matplotlib, Langdetect, Git, and GitHub.

## Execution Order

1. `python generate_data.py`
2. `python eda.py`
3. `python preprocessing.py`
4. `python tfidf_analysis.py`
5. `python word2vec_analysis.py`
6. `python classification.py`

## Limitations

This project uses synthetic data for educational and demonstration purposes. The limited number of independent question patterns restricts model generalizability.

Majority voting is used as a simplified label correction technique. Semantic grouping is limited, and additional paraphrases may remain across evaluation splits. Language detection may also be unreliable for short questions.

Production implementation would require representative enterprise data, expert-validated labels, more comprehensive semantic grouping, independent evaluation datasets, monitoring, and governance.

## Future Enhancements

- Pretrained sentence transformer embeddings.
- Multilingual semantic search.
- Automated semantic duplicate detection.
- Human-in-the-loop label validation.
- Confidence calibration and uncertainty-based routing.
- API deployment and model monitoring.