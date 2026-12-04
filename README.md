# Ham vs. Spam: Text Classification

> SMS spam detection · Bag of words · Logistic Regression · Decision Tree · KNN · Python · Scikit-learn

Building a spam filter for text messages, and showing step by step what improves it and why.

---

## Key Findings

- **Accuracy is misleading here.** 87.6% of the messages are ham, so a filter that always says "ham" reaches 87.5% accuracy while catching **no spam at all**. The project focuses on precision, recall and F1 for the spam class.
- **The best model is a Logistic Regression with character n-grams** (`C=10`, balanced class weights, threshold 0.5). On the test set it reaches **precision 0.993, recall 0.913 and F1 0.951**: it catches 147 of 161 spam messages and blocks **1 of 1,129 real messages**.
- **Character n-grams gave the biggest improvement.** They capture symbols, digits and glued or misspelled words (for example phone numbers and prices) that the default word tokenizer discards.
- **Not every common idea helped:** bigrams made no difference, removing English stopwords hurt, and TF-IDF only worked after increasing the regularization parameter `C`.
- For a spam filter, a **false positive** (a real message sent to the spam folder) is usually worse than a **false negative** (one spam message in the inbox), so the model was chosen with a precision target of at least 99%.

---

## Project Description

**Goal:** predict whether an SMS message is **ham** (normal) or **spam** (unwanted), treating spam as the positive class.

**Questions the project answers**

1. How well can a simple model separate spam from ham using only the words in the message?
2. Is accuracy enough to judge a spam filter, or are other metrics needed?
3. Which mistake is worse for a spam filter: a false positive or a false negative?
4. Which text-processing choices improve the model, and which do not?

**Workflow**

1. **Exploratory Data Analysis:** size, missing values, duplicates, class balance, example messages, message length and most common words.
2. **Cleaning and labels:** HTML character decoding, lowercasing, whitespace normalization, duplicate removal and numeric labels (`spam = 1`, `ham = 0`).
3. **Stratified train/test split (75% / 25%)**, done before any vectorization to avoid data leakage.
4. **Vectorization** with `CountVectorizer`, fitted only on the training text.
5. **Baseline:** a `DummyClassifier` that always predicts "ham".
6. **Models:** Logistic Regression, Decision Tree and K-Nearest Neighbors (cosine distance).
7. **Evaluation:** confusion matrix, precision, recall, F1 and accuracy, with a focus on the spam class.
8. **Error analysis:** reading the real messages that the model got wrong.
9. **Improvements:** comparing text features with 5-fold cross-validation, tuning with `GridSearchCV`, and choosing the decision threshold from out-of-fold probabilities.
10. **Conclusion and recommendation.**

---

## Data Source

| Field | Detail |
|---|---|
| Dataset | SMS Spam Collection (Kaggle / UCI) |
| Original records | 5,572 |
| Records after cleaning | 5,157 |
| Class balance after cleaning | 87.6% ham (4,515) / 12.4% spam (642) |
| File | `data/spam.csv` |
| Format | CSV |

Each row is a text message labeled `ham` or `spam`.

The dataset is stored locally in the data/ directory.

**Loading notes:** the file needs `encoding='latin-1'`. It also contains three nearly empty extra columns, which are dropped, and the pound symbol appears as `å£`.

---

## Data Processing and Methodology

### Data Cleaning

- No missing values in `label` or `message`.
- HTML characters were decoded (for example `&lt;#&gt;` became `<#>`), text was lowercased and extra spaces were collapsed. Punctuation, digits and symbols were **kept on purpose**, because they can be spam signals.
- **415 duplicated messages were removed** (403 exact duplicates plus 12 that matched only after cleaning). No identical message had conflicting labels. Duplicates are removed before splitting so the same message cannot appear in both train and test.

### Split and vectorization

- 75% train (3,867 messages) and 25% test (1,290 messages, 161 of them spam), stratified by label, `random_state=42`.
- The vectorizer learns its vocabulary **only from the training text**, and the test text is transformed with that vocabulary.

### Selection and tuning

- Text features were compared with **5-fold cross-validation on the training set only**, inside a `Pipeline`, so the vectorizer is refitted in every fold.
- Logistic Regression was tuned with `GridSearchCV` (vectorizer, `C`, `class_weight`), and the Decision Tree's `max_depth` and `min_samples_split` were tuned the same way.
- The decision threshold was chosen with a policy defined **before** looking at the test set (precision of at least 99%), using out-of-fold probabilities from the training set.
- The test set was used only for the final evaluation.

---

## Results

### Models on the test set

| Model | Accuracy | Precision | Recall | F1 | Real messages blocked (FP) | Spam missed (FN) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline: always ham | 0.875 | 0.000 | 0.000 | 0.000 | 0 | 161 |
| Logistic Regression (word counts) | 0.981 | 0.993 | 0.857 | 0.920 | 1 | 23 |
| Decision Tree (no limits) | 0.966 | 0.882 | 0.839 | 0.860 | 18 | 26 |
| KNN (k=5, cosine) | 0.968 | 0.984 | 0.758 | 0.856 | 2 | 39 |
| Decision Tree (tuned) | 0.979 | 0.941 | 0.888 | 0.914 | 9 | 18 |
| **Logistic Regression (char n-grams, tuned)** | **0.988** | **0.993** | **0.913** | **0.951** | **1** | **14** |

The untuned Decision Tree reached a train accuracy of 1.000 (depth 55), a clear case of overfitting. Limiting its depth to 10 reduced its test errors.

### Comparing text features (Logistic Regression, 5-fold CV on the training set)

| Text features | CV F1 (mean) | CV F1 (std) |
|---|---:|---:|
| Count + character n-grams | 0.938 | 0.009 |
| Count + keep one-character words (`u`, `2`) | 0.918 | 0.010 |
| Count (default) | 0.897 | 0.016 |
| Count + bigrams | 0.895 | 0.012 |
| Count + English stopwords removed | 0.871 | 0.016 |
| TF-IDF | 0.824 | 0.015 |
| TF-IDF + bigrams | 0.758 | 0.016 |

TF-IDF was unfairly penalized at the default regularization: with `C=10` it reached 0.913 and with `C=100` 0.922. After tuning `C` and `class_weight`, the best configuration (character n-grams, `C=10`, balanced) reached a CV F1 of **0.952**, and the test F1 (0.951) matched it. Many of the top settings are within the noise of each other (std of about 0.015).

### Error analysis

The 23 spam messages missed by the first Logistic Regression showed four patterns: obvious spam just below the 0.5 threshold, short service notifications without typical spam words, spam that reads like a normal message, and misspelled or glued words. The single false positive was a long forwarded warning full of phone vocabulary (`call`, `mobile`, `sim card`), which is the model's strongest spam signal.

---

## Visualizations in the Notebook

**Charts**

- Class balance: bar chart of ham vs. spam counts.
- Message length by class: histograms (density) showing that spam is longer and clusters near the 160-character SMS limit.
- Confusion matrices for the baseline, Logistic Regression, Decision Tree, KNN and the final tuned model.
- Model comparison: grouped bar chart of precision, recall and F1 on the test set.

**Tables and rankings**

- Most common words in ham vs. spam, and the words with the strongest weights in Logistic Regression.
- Decision Tree feature importances.
- Cross-validated comparison of text features, and the `GridSearchCV` results.
- Threshold table (precision, recall, false positives and false negatives for each threshold).
- Side-by-side comparison of all models, including false positive and miss rates.

---

## Repository Structure

```text
Ham vs. Spam/
│
├── data/
│   └── spam.csv
│
├── Ham_vs_Spam.ipynb
│
└── README.md
```

---

## How to Run

### Requirements

Python 3.13 or later and Jupyter Notebook.

```bash
pip install pandas numpy matplotlib seaborn scikit-learn ipykernel
```

### Run the notebook

```bash
git clone https://github.com/cdmunozs/Ham-vs.-Spam-Text-Classification.git
cd "Ham vs. Spam"
jupyter notebook
```

Open `Ham_vs_Spam.ipynb`, select a Python kernel with the libraries installed, and run the cells in order. Make sure `spam.csv` is inside the `data/` folder first.

---

## Tech Stack

- **Python:** main language.
- **Pandas and NumPy:** data manipulation.
- **Matplotlib and Seaborn:** visualization.
- **Scikit-learn:** vectorization, models, pipelines, cross-validation and evaluation.
- **Jupyter Notebook:** analysis and documentation.

---

## Limitations and Future Work

**Limitations**

- The test set has only 161 spam messages, so one message changes recall by about 0.6 percentage points, and the false positive rate (1 in 1,129) is very uncertain. All results come from a single train/test split.
- The dataset is old (it includes messages about Euro 2004), so current spam tactics may differ, and a real deployment would need retraining on recent data.
- The best configuration was selected among many options with cross-validation. The test result matched it, but a new dataset would be the real check.

**Future work**

- Combine word features and character n-grams in one model (`FeatureUnion`) and test whether they complement each other.
- Choose the threshold using explicit costs for false positives and false negatives.
- Add an ROC curve and test other models (for example, Random Forest or Naive Bayes).

---

## Author

Carlos Daniel Muñoz Sánchez

[GitHub](https://github.com/cdmunozs)
