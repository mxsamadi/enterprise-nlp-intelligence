# Enterprise NLP Question Intelligence

## Project Overview

An end-to-end Natural Language Processing (NLP) and machine learning project designed to analyze, classify, and retrieve enterprise employee questions across HR, Finance, and Marketing.

The project demonstrates data quality assessment, multilingual text processing, NLP feature engineering, similarity search, model customization, hyperparameter optimization, leakage prevention, and AI-generated ML code review.

## Business Use Cases

- **HR:** PTO requests, employee benefits, payroll, and leave policies.
- **Finance:** Expense reimbursement, invoice processing, budget approval, and financial reporting.
- **Marketing:** Lead generation, customer segmentation, sales conversion, and campaign performance.

## Key Features

- Analysis of 1,000 synthetic enterprise Q&A records.
- Missing value and duplicate detection.
- Identification of conflicting answers and inconsistent labels.
- Multilingual language detection.
- Text normalization and tokenization.
- TF-IDF feature extraction and cosine similarity.
- Word2Vec embeddings and similarity search.
- Multiclass classification using Logistic Regression.
- Model customization and hyperparameter optimization.
- Intent-based data splitting to prevent data leakage.
- Stratified group cross-validation.
- AI-generated ML code review.

## Dataset Design

The synthetic dataset simulates enterprise employee questions across three business departments.

| Dataset Component | Value |
|---|---:|
| Total records | 1,000 |
| Business departments | 3 |
| Independent English business intents | 60 |
| English question templates | 25 |
| Original English questions | 900 |
| Multilingual questions | 50 |
| Duplicate records injected | 50 |
| Missing values per question, answer, and label column | 1.5% |

The dataset intentionally introduces missing values, duplicate records, conflicting answers, and inconsistent labels to simulate real-world data quality challenges.

The final exact duplicate count may be lower than the number of injected duplicates because some records are subsequently modified.

## Exploratory Data Analysis

The EDA pipeline evaluates:

- Dataset structure and completeness.
- Missing values and exact duplicates.
- Question frequency and label distribution.
- Question and answer lengths.
- Conflicting answers.
- Inconsistent classification labels.
- Language distribution through preprocessing.
- Potential sources of data leakage.

These analyses highlight the importance of data quality, label validation, and data diversity before model development.

## NLP Feature Engineering

### TF-IDF

TF-IDF converts text into numerical feature vectors based on term frequency and inverse document frequency.

The project explores:

- Unigrams and bigrams.
- Stop-word removal.
- Sublinear term frequency.
- Document frequency thresholds.
- Cosine similarity.
- Question retrieval and duplicate detection.

### Word2Vec

Word2Vec learns dense word embeddings based on contextual relationships within the training corpus.

The implementation uses:

- Skip-gram architecture.
- 50-dimensional word embeddings.
- Context window of three words.
- Sentence embeddings through word-vector averaging.
- Out-of-vocabulary handling.
- Cosine similarity for question retrieval.

## Machine Learning Models

Four classification approaches are implemented and evaluated:

1. Baseline TF-IDF + Logistic Regression.
2. Customized TF-IDF + Logistic Regression.
3. Word2Vec + Logistic Regression.
4. Optimized TF-IDF + Logistic Regression using GridSearchCV.

## Model Evaluation Strategy

To reduce semantic data leakage, questions sharing the same underlying synthetic business intent are assigned to the same evaluation partition.

| Evaluation Component | Value |
|---|---:|
| Training questions | 591 |
| Testing questions | 235 |
| Training intents | 42 |
| Testing intents | 18 |
| Overlapping intent groups | 0 |
| Cross-validation folds | 3 |

Additional evaluation practices include:

- Exclusion of questions with conflicting classification labels.
- Removal of normalized duplicate questions.
- Training-only feature fitting for classification.
- Stratified group cross-validation.
- Hyperparameter optimization using Macro-F1.
- Evaluation using accuracy, precision, recall, and Macro-F1.

The classification experiment focuses on English-language questions.

## Model Performance

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| **Baseline TF-IDF** | **53.19%** | **52.90%** |
| Customized TF-IDF | 49.36% | 48.60% |
| Word2Vec | 43.83% | 44.55% |
| **Optimized TF-IDF** | **53.19%** | **52.90%** |

### Cross-Validation Results

| Metric | Result |
|---|---:|
| Best cross-validation Macro-F1 | 75.70% |
| Optimized model test Macro-F1 | 52.90% |
| Generalization gap | 22.80 percentage points |

Generated model comparison results are available in `data/model_comparison.csv`.

## Key Findings

- The baseline TF-IDF model outperformed Word2Vec on the limited synthetic dataset.
- Hyperparameter optimization did not improve held-out performance.
- Increased model complexity does not necessarily lead to better generalization.
- Marketing questions achieved stronger classification performance than HR and Finance questions.
- Shared sentence structures can produce misleading lexical similarity scores.
- Word2Vec performance is sensitive to vocabulary coverage and training corpus size.
- Intent-based splitting provides a more challenging assessment of generalization to unseen business topics.
- The gap between cross-validation and test performance highlights the need for greater data diversity and independent evaluation.

## Model Customization and Optimization

The project explores customization through:

- Unigrams and bigrams.
- Sublinear term frequency.
- Logistic Regression regularization strength.
- Class weighting.
- Word2Vec embedding dimensions.
- Context window size.
- Skip-gram architecture.
- GridSearchCV.
- Stratified group cross-validation.

### Best Hyperparameters

| Parameter | Selected Value |
|---|---|
| Regularization parameter (C) | 1 |
| Class weight | None |
| N-gram range | (1, 1) |
| Sublinear TF | True |

## AI-Generated ML Code Review

The repository includes `word2vec_bad.py`, an intentionally flawed educational example designed to demonstrate common risks in AI-generated machine learning implementations.

The code review addresses:

- Incorrect tokenization.
- Training and testing data leakage.
- Missing value handling.
- Out-of-vocabulary errors.
- Inconsistent preprocessing.
- Unjustified hyperparameters.
- Reproducibility issues.
- Missing model evaluation.
- Unsupported production-readiness claims.

This file is provided exclusively for code review practice and is not intended for execution or production use.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Gensim
- Matplotlib
- Langdetect
- Git and GitHub

## Repository Structure

```text
enterprise-nlp-intelligence/
├── data/
│   ├── employee_qa.csv
│   ├── processed_qa.csv
│   ├── label_distribution.png
│   └── model_comparison.csv
├── generate_data.py
├── eda.py
├── preprocessing.py
├── tfidf_analysis.py
├── word2vec_analysis.py
├── word2vec_bad.py
├── classification.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

```bash
git clone https://github.com/mxsamadi/enterprise-nlp-intelligence.git
cd enterprise-nlp-intelligence
python -m pip install -r requirements.txt
```

Python 3.12 is recommended for compatibility with the project dependencies.

## Execution Order

```bash
python generate_data.py
python eda.py
python preprocessing.py
python tfidf_analysis.py
python word2vec_analysis.py
python classification.py
```

## Limitations

This project uses synthetic data for educational and demonstration purposes.

Although the dataset contains 1,000 records, it includes only 60 independent English business intents. Template-generated questions do not fully represent the linguistic diversity of real enterprise data.

Intent-based grouping relies on known synthetic intent identifiers. Real-world applications would require semantic clustering or expert annotation to identify related questions.

Additional limitations include:

- Limited training corpus for Word2Vec.
- Potential language detection errors for short questions.
- Limited handling of abbreviations and synonyms.
- Potential label noise.
- Uncalibrated classification probabilities.
- Limited independent evaluation data.
- Similarity thresholds that require further validation.

The reported results should not be interpreted as production-level performance.

## Future Enhancements

- Pretrained sentence transformer embeddings.
- Transformer-based text classification.
- Multilingual semantic search.
- Automated semantic duplicate detection.
- Domain-specific abbreviation normalization.
- Human-in-the-loop label validation.
- Confidence calibration and uncertainty-based routing.
- Independent enterprise evaluation datasets.
- FastAPI deployment.
- Model monitoring and governance.

## Conclusion

This project demonstrates an end-to-end approach to enterprise NLP, from data quality assessment and feature engineering to model development, customization, evaluation, and code review.

The results emphasize the importance of rigorous evaluation, leakage prevention, data diversity, and selecting models based on empirical evidence rather than complexity alone.