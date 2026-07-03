# Feature Engineering

## 1. Introduction

Building on the problem identified in Assignment 1 — the detection of AI-generated phishing emails using a BERT-based Machine Learning system — this assignment focuses on identifying the **key features** that will be used by the model and the **feature engineering methods** that will be applied to transform raw email data into meaningful inputs suitable for model training.

Feature engineering is a critical step in any machine learning pipeline. It directly influences the model's ability to learn discriminative patterns, and its quality significantly impacts overall classification performance.

---

## 2. Raw Input Data

The primary data source is the **Phishing Email Dataset** from Kaggle, which contains:
- **email_text:** The raw body and/or subject content of each email.
- **label:** Binary classification label — `1` (phishing) or `0` (legitimate).

Before features can be extracted, raw data must be explored and cleaned.

---

## 3. Exploratory Data Analysis (EDA)

Before feature engineering, Exploratory Data Analysis (EDA) is performed to understand the dataset's characteristics:

### 3.1 Label Distribution
- Check class balance (phishing vs. legitimate).
- Identify potential class imbalance that may require resampling or weighted loss functions.

### 3.2 Text Length Analysis
- Compute the word count and character count for each email.
- Observe distribution of text lengths — phishing emails may be shorter/longer on average.
- Use this to determine the optimal BERT `max_length` parameter for tokenization (commonly 128 or 256 tokens).

### 3.3 Vocabulary Analysis
- Identify high-frequency words in phishing vs. legitimate emails.
- Generate word clouds for visual representation.
- Look for unique vocabulary patterns such as urgency words ("immediately," "verify," "suspended").

### 3.4 Special Element Analysis
- Detect presence of URLs, HTML tags, and special characters.
- Identify suspicious patterns like misspelled domain names or unusual encodings.

---

## 4. Feature Categories

The features required for the BERT-based phishing email detection model fall into three broad categories:

### 4.1 Textual (Linguistic) Features — Primary Features for BERT

These are the core features consumed by the BERT model:

| Feature | Description | Engineering Method |
|---|---|---|
| **Token IDs (input_ids)** | Numeric IDs of wordpiece tokens | BERT Tokenization (`BertTokenizer`) |
| **Attention Mask** | Binary mask (1=real token, 0=padding) | BERT Tokenization |
| **Token Type IDs** | Segment IDs (for sentence-pair tasks) | BERT Tokenization (defaults to 0 for single sequence) |
| **[CLS] Token Representation** | Aggregate embedding of entire email | Extracted from BERT output hidden states |

### 4.2 Handcrafted (Statistical) Linguistic Features

These features provide auxiliary signals that complement BERT's contextual embeddings:

| Feature | Description | Value Type |
|---|---|---|
| **Email Text Length** | Total character count of email | Integer |
| **Word Count** | Total number of words in email | Integer |
| **Average Word Length** | Mean character length per word | Float |
| **Sentence Count** | Number of sentences detected | Integer |
| **Exclamation Mark Count** | Frequency of `!` (urgency indicator) | Integer |
| **Question Mark Count** | Frequency of `?` | Integer |
| **Uppercase Ratio** | Ratio of uppercase to total characters | Float (0–1) |
| **URL Count** | Number of URLs/hyperlinks detected | Integer |
| **Unique Domain Count** | Number of unique domains in URLs | Integer |
| **Has Suspicious Keywords** | Presence of high-risk words (e.g., "verify", "password") | Binary (0/1) |
| **Spelling Error Rate** | Fraction of misspelled words | Float (0–1) |
| **Punctuation Density** | Ratio of punctuation to total characters | Float (0–1) |

### 4.3 Structural/Metadata Features

These features describe the structure and format of the email:

| Feature | Description | Value Type |
|---|---|---|
| **Has HTML Content** | Whether the email contains HTML tags | Binary (0/1) |
| **Contains Attachment Reference** | Whether the email mentions an attachment | Binary (0/1) |
| **Sentiment Score** | Sentiment polarity (positive/negative/neutral) | Float |
| **Urgency Score** | Count of urgency-related words | Integer |

---

## 5. Feature Engineering Methods

### 5.1 Text Preprocessing Pipeline

Before feeding text into BERT, the following preprocessing steps are applied:

```
Raw Email Text
      ↓
1. Lowercasing (for handcrafted features only — NOT for BERT)
      ↓
2. HTML Tag Removal (using BeautifulSoup or regex)
      ↓
3. URL Extraction and Replacement (replace URLs with [URL] token)
      ↓
4. Special Character Normalization
      ↓
5. Whitespace Normalization
      ↓
6. Language Detection (retain English emails only)
      ↓
Cleaned Email Text → (a) BERT Tokenizer | (b) Handcrafted Feature Extraction
```

### 5.2 BERT Tokenization (Primary Feature Engineering)

**BERT tokenization** transforms raw text into the structured numerical inputs required by the BERT model:

- **Tokenizer:** `bert-base-uncased` from HuggingFace Transformers.
- **Max Token Length:** Set to `128` tokens (balances memory efficiency and context coverage).
- **Padding:** All sequences padded to `max_length` with `[PAD]` tokens.
- **Truncation:** Sequences exceeding `max_length` are truncated.
- **Output tensors:**
  - `input_ids` — token ID sequence.
  - `attention_mask` — identifies real vs. padding tokens.
  - `token_type_ids` — segment identifiers.

```python
from transformers import BertTokenizer

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
encoded = tokenizer(
    email_text,
    max_length=128,
    padding='max_length',
    truncation=True,
    return_tensors='pt'
)
```

### 5.3 TF-IDF Vectorization (Supplementary)

Term Frequency-Inverse Document Frequency (TF-IDF) is applied to create a bag-of-words style feature matrix that captures word importance across the corpus:
- Highlights discriminative keywords that frequently appear in phishing emails but rarely in legitimate emails.
- Used as a supplementary feature alongside BERT embeddings if a hybrid model is explored.

### 5.4 Handcrafted Feature Extraction

Python libraries used for handcrafted feature engineering:
- **`re` (regex):** URL detection, pattern matching, special character counting.
- **`nltk` / `spacy`:** Sentence tokenization, spelling, stop word detection.
- **`TextBlob`:** Sentiment analysis and polarity scoring.
- **`BeautifulSoup`:** HTML tag detection and removal.

### 5.5 Feature Scaling and Normalization

Handcrafted numerical features are normalized using:
- **Min-Max Scaling:** Scales features to [0, 1] range — appropriate for dense neural network layers.
- **StandardScaler:** Zero-mean, unit-variance scaling for statistical features.

### 5.6 Handling Class Imbalance

If the dataset is imbalanced (more legitimate than phishing emails):
- **Oversampling:** Use SMOTE (Synthetic Minority Oversampling Technique) on handcrafted features.
- **Class Weighting:** Apply inverse class-frequency weights in the loss function.
- **Stratified Splitting:** Ensure proportional class representation in train/validation/test splits.

---

## 6. Train-Validation-Test Split

The preprocessed dataset is split using stratified sampling to maintain class proportions:

| Split | Percentage | Purpose |
|---|---|---|
| Training Set | 70% | Model training and weight optimization |
| Validation Set | 15% | Hyperparameter tuning and early stopping |
| Test Set | 15% | Final unbiased model evaluation |

---

## 7. Feature Importance and Selection Justification

### Why BERT Tokenization is the Primary Feature?
- BERT's bidirectional attention mechanism captures rich contextual relationships in email text.
- It understands semantic meaning, not just keyword presence.
- Fine-tuning BERT on domain-specific phishing data adapts its general language knowledge to the specific task.

### Why Include Handcrafted Features?
- Handcrafted features provide **interpretable, human-understandable signals** that complement BERT's black-box representations.
- Features like URL count and urgency score are **domain-specific indicators** grounded in cybersecurity expertise.
- They serve as a **safety net** in cases where BERT may miss structural or statistical patterns.

---

## 8. Summary of Features

| Feature Group | Count | Engineering Method |
|---|---|---|
| BERT Token Features | 3 tensors | BertTokenizer (`bert-base-uncased`) |
| Statistical Text Features | 12 features | Python regex, NLTK, spacy |
| Structural Features | 4 features | BeautifulSoup, regex |
| TF-IDF Vectors | Variable | `sklearn.TfidfVectorizer` |

---

## 9. Conclusion

This assignment has identified and described all the critical features required to build an effective phishing email detection model. The feature engineering pipeline combines the power of BERT's contextual tokenization with handcrafted statistical and structural features. This multi-layered approach ensures that the model captures both **deep semantic patterns** and **surface-level structural signals** that are characteristic of AI-generated phishing emails. The next assignment will use these features to design the complete Machine Learning model architecture.
