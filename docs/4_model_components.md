# Model Components

## 1. Introduction

This Continuous Assessment Test (CAT 1) describes the **specific components** that would be developed to implement the Machine Learning model designed in Assignment 3. Each component is described in terms of its purpose, implementation details, inputs, outputs, and role within the overall phishing email detection system.

The model is built using **PyTorch** and **HuggingFace Transformers**, implementing a fine-tuned **BERT** (Bidirectional Encoder Representations from Transformers) model for binary classification of emails as phishing or legitimate.

---

## 2. System Architecture Overview

The complete ML system consists of seven major components:

```
┌──────────────────────────────────────────────────────────────────────┐
│  COMPONENT 1: Data Ingestion & EDA Module                           │
└────────────────────────────┬─────────────────────────────────────────┘
                             ↓
┌──────────────────────────────────────────────────────────────────────┐
│  COMPONENT 2: Data Preprocessing & Cleaning Module                  │
└────────────────────────────┬─────────────────────────────────────────┘
                             ↓
┌──────────────────────────────────────────────────────────────────────┐
│  COMPONENT 3: Dataset Splitting Module                              │
└────────────────────────────┬─────────────────────────────────────────┘
                             ↓
┌──────────────────────────────────────────────────────────────────────┐
│  COMPONENT 4: Tokenization & Dataset Preparation Module             │
└────────────────────────────┬─────────────────────────────────────────┘
                             ↓
┌──────────────────────────────────────────────────────────────────────┐
│  COMPONENT 5: BERT Model Setup & Training Module                    │
└────────────────────────────┬─────────────────────────────────────────┘
                             ↓
┌──────────────────────────────────────────────────────────────────────┐
│  COMPONENT 6: Model Evaluation Module                               │
└────────────────────────────┬─────────────────────────────────────────┘
                             ↓
┌──────────────────────────────────────────────────────────────────────┐
│  COMPONENT 7: Model Saving & Inference Module                       │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 3. Component 1: Data Ingestion and EDA Module

### 3.1 Purpose
Load the raw phishing email dataset from CSV format and perform exploratory data analysis to understand its characteristics before modeling.

### 3.2 Sub-components

#### 3.2.1 Dataset Loader
- **Library:** `pandas`
- **Function:** `pd.read_csv('phishing_email.csv')`
- **Output:** DataFrame with columns: `email_text`, `label`
- **Validation:** Check for null values, duplicate rows, encoding errors.

#### 3.2.2 Label Distribution Analyzer
- Counts instances of each class (0=legitimate, 1=phishing).
- Computes class imbalance ratio.
- Generates bar chart visualization using `matplotlib`.

```python
import matplotlib.pyplot as plt
df['label'].value_counts().plot(kind='bar', color=['steelblue','tomato'])
plt.title('Label Distribution')
plt.xlabel('Email Type')
plt.ylabel('Count')
plt.show()
```

#### 3.2.3 Text Length Analyzer
- Computes character count and word count per email.
- Plots histograms to identify distributions.
- Identifies outliers (very short or very long emails).

```python
df['text_length'] = df['email_text'].apply(len)
df['word_count']  = df['email_text'].apply(lambda x: len(x.split()))
df[['text_length', 'word_count']].hist(bins=50, figsize=(12,4))
```

#### 3.2.4 Keyword Frequency Analyzer
- Uses `nltk.FreqDist` to compute top-N most frequent words per class.
- Generates word clouds using `wordcloud` library.

### 3.3 Component Inputs/Outputs

| | Details |
|---|---|
| **Input** | Raw CSV file (`phishing_email.csv`) |
| **Output** | Cleaned pandas DataFrame, EDA visualization plots |

---

## 4. Component 2: Data Preprocessing and Cleaning Module

### 4.1 Purpose
Transform raw email text into clean, normalized text suitable for tokenization and feature extraction.

### 4.2 Sub-components

#### 4.2.1 HTML Tag Remover
- Uses `BeautifulSoup` to strip all HTML markup from email text.
```python
from bs4 import BeautifulSoup
def remove_html(text):
    return BeautifulSoup(text, 'html.parser').get_text()
```

#### 4.2.2 URL Normalizer
- Detects URLs using regex and replaces with `[URL]` placeholder token.
```python
import re
def normalize_urls(text):
    return re.sub(r'https?://\S+|www\.\S+', '[URL]', text)
```

#### 4.2.3 Special Character Cleaner
- Removes non-ASCII characters, excessive whitespace, and control characters.
```python
def clean_text(text):
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text
```

#### 4.2.4 Preprocessing Pipeline Orchestrator
- Chains all sub-components into a single `preprocess()` function applied to the entire DataFrame via `df['email_text'].apply(preprocess)`.

### 4.3 Component Inputs/Outputs

| | Details |
|---|---|
| **Input** | Raw pandas DataFrame |
| **Output** | DataFrame with cleaned `email_text` column |

---

## 5. Component 3: Dataset Splitting Module

### 5.1 Purpose
Divide the dataset into training, validation, and test sets with stratification to maintain class proportions.

### 5.2 Implementation

```python
from sklearn.model_selection import train_test_split

# Step 1: Split into train (70%) and temp (30%)
X_train, X_temp, y_train, y_temp = train_test_split(
    df['email_text'], df['label'],
    test_size=0.30, random_state=42, stratify=df['label']
)

# Step 2: Split temp into validation (50% of 30% = 15%) and test (50% of 30% = 15%)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50, random_state=42, stratify=y_temp
)
```

### 5.3 Component Inputs/Outputs

| | Details |
|---|---|
| **Input** | Cleaned DataFrame |
| **Output** | 6 arrays: X_train, X_val, X_test, y_train, y_val, y_test |
| **Split Ratio** | 70% train / 15% validation / 15% test |

---

## 6. Component 4: Tokenization and Dataset Preparation Module

### 6.1 Purpose
Convert cleaned email text into tokenized tensors using BERT's tokenizer, and wrap the data into PyTorch Datasets and DataLoaders for efficient batch training.

### 6.2 Sub-components

#### 6.2.1 BERT Tokenizer Wrapper
```python
from transformers import BertTokenizer

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

def tokenize_data(texts, max_length=128):
    return tokenizer(
        list(texts),
        max_length=max_length,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
```

#### 6.2.2 PhishingEmailDataset Class (PyTorch Dataset)
```python
from torch.utils.data import Dataset
import torch

class PhishingEmailDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels    = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels.iloc[idx], dtype=torch.long)
        return item
```

#### 6.2.3 DataLoader Factory
```python
from torch.utils.data import DataLoader

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=16, shuffle=False)
test_loader  = DataLoader(test_dataset,  batch_size=16, shuffle=False)
```

### 6.3 Component Inputs/Outputs

| | Details |
|---|---|
| **Input** | Text arrays and label arrays for each split |
| **Output** | PyTorch DataLoaders for train, validation, and test sets |

---

## 7. Component 5: BERT Model Setup and Training Module

### 7.1 Purpose
Initialize the BERT model with a classification head and execute the training loop across epochs.

### 7.2 Sub-components

#### 7.2.1 Model Initializer
```python
from transformers import BertForSequenceClassification

model = BertForSequenceClassification.from_pretrained(
    'bert-base-uncased',
    num_labels=2
)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
```

#### 7.2.2 Optimizer and Scheduler Setup
```python
from transformers import AdamW, get_linear_schedule_with_warmup

optimizer = AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
total_steps = len(train_loader) * EPOCHS
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=int(0.1 * total_steps),
    num_training_steps=total_steps
)
```

#### 7.2.3 Training Loop
- Iterates over epochs and batches.
- Forward pass, loss computation, backward pass, gradient clipping.
- Calls optimizer and scheduler step.
- Computes and logs training loss and accuracy per epoch.

```python
for epoch in range(EPOCHS):
    model.train()
    for batch in train_loader:
        optimizer.zero_grad()
        outputs = model(
            input_ids=batch['input_ids'].to(device),
            attention_mask=batch['attention_mask'].to(device),
            labels=batch['labels'].to(device)
        )
        loss = outputs.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
```

#### 7.2.4 Validation Loop
- After each epoch, evaluates model on validation set.
- Computes validation loss and accuracy.
- Implements early stopping based on validation loss.

#### 7.2.5 Early Stopping Handler
- Monitors validation loss improvement.
- Patience of 2 epochs before stopping.
- Saves best model checkpoint automatically.

### 7.3 Component Inputs/Outputs

| | Details |
|---|---|
| **Input** | Training and validation DataLoaders |
| **Output** | Trained BERT model, training history (loss & accuracy curves) |

---

## 8. Component 6: Model Evaluation Module

### 8.1 Purpose
Comprehensively assess the trained model's performance on the held-out test set using multiple metrics.

### 8.2 Sub-components

#### 8.2.1 Inference Engine
- Runs model in `torch.no_grad()` mode on test batches.
- Collects predicted labels and ground truth labels.

```python
model.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for batch in test_loader:
        outputs = model(
            input_ids=batch['input_ids'].to(device),
            attention_mask=batch['attention_mask'].to(device)
        )
        preds = torch.argmax(outputs.logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(batch['labels'].numpy())
```

#### 8.2.2 Metrics Calculator
```python
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score,
                              roc_auc_score, confusion_matrix,
                              classification_report)

print("Accuracy :", accuracy_score(all_labels, all_preds))
print("Precision:", precision_score(all_labels, all_preds))
print("Recall   :", recall_score(all_labels, all_preds))
print("F1 Score :", f1_score(all_labels, all_preds))
print("ROC-AUC  :", roc_auc_score(all_labels, all_preds))
print(classification_report(all_labels, all_preds))
```

#### 8.2.3 Confusion Matrix Visualizer
- Plots a heatmap of the confusion matrix using `seaborn`.
- Displays True Positives, True Negatives, False Positives, False Negatives.

#### 8.2.4 ROC Curve Plotter
- Plots the Receiver Operating Characteristic (ROC) curve.
- Displays AUC score for model discrimination capability.

#### 8.2.5 Training Curves Plotter
- Plots training vs. validation loss and accuracy across epochs.
- Used to diagnose overfitting or underfitting.

### 8.3 Component Inputs/Outputs

| | Details |
|---|---|
| **Input** | Trained model, test DataLoader |
| **Output** | Evaluation metrics, confusion matrix, ROC curve, training curves |

---

## 9. Component 7: Model Saving and Inference Module

### 9.1 Purpose
Persist the trained model to disk for future use and provide a reusable inference function for classifying new, unseen emails.

### 9.2 Sub-components

#### 9.2.1 Model Serializer
```python
# Save model and tokenizer
model.save_pretrained('./saved_model/phishing_bert')
tokenizer.save_pretrained('./saved_model/phishing_bert')
print("Model and tokenizer saved successfully.")
```

#### 9.2.2 Model Loader
```python
from transformers import BertForSequenceClassification, BertTokenizer

loaded_model = BertForSequenceClassification.from_pretrained('./saved_model/phishing_bert')
loaded_tokenizer = BertTokenizer.from_pretrained('./saved_model/phishing_bert')
loaded_model.to(device)
```

#### 9.2.3 Real-Time Inference Function
```python
def classify_email(email_text):
    """Classify a single email as Phishing or Legitimate."""
    encoding = loaded_tokenizer(
        email_text,
        return_tensors='pt',
        max_length=128,
        padding='max_length',
        truncation=True
    )
    encoding = {k: v.to(device) for k, v in encoding.items()}
    loaded_model.eval()
    with torch.no_grad():
        outputs = loaded_model(**encoding)
    pred = torch.argmax(outputs.logits, dim=1).item()
    confidence = torch.softmax(outputs.logits, dim=1).max().item()
    label = "🚨 PHISHING" if pred == 1 else "✅ LEGITIMATE"
    return f"{label} (Confidence: {confidence:.2%})"
```

### 9.3 Component Inputs/Outputs

| | Details |
|---|---|
| **Input** | Trained model object; raw email string for inference |
| **Output** | Saved model files; classification result with confidence score |

---

## 10. Component Integration Summary

| Component | Role | Key Libraries |
|---|---|---|
| **1. Data Ingestion & EDA** | Load and understand the data | pandas, matplotlib, seaborn, wordcloud |
| **2. Preprocessing** | Clean and normalize email text | BeautifulSoup, regex, NLTK |
| **3. Dataset Splitting** | Partition data for train/val/test | scikit-learn |
| **4. Tokenization & Dataset Prep** | Convert text to BERT input tensors | HuggingFace Transformers, PyTorch |
| **5. Model Setup & Training** | Initialize and train BERT | PyTorch, HuggingFace Transformers |
| **6. Model Evaluation** | Assess model performance | scikit-learn, matplotlib, seaborn |
| **7. Model Saving & Inference** | Persist and deploy the model | HuggingFace Transformers, PyTorch |

---

## 11. Conclusion

This CAT has described all seven major components that form the complete Machine Learning pipeline for AI-generated phishing email detection. Each component is clearly defined with its purpose, implementation code, and input/output specifications. Together, these components create a modular, maintainable, and scalable system. The comprehensive documentation of the full system, including diagrams and evaluation results, is provided in CAT 2.
