# Model Design

## 1. Introduction

Building upon the problem statement (Assignment 1) and feature engineering pipeline (Assignment 2), this assignment presents a **comprehensive design** of the Machine Learning model that will be used to detect AI-generated phishing emails. The model is based on **fine-tuned BERT (Bidirectional Encoder Representations from Transformers)** for binary text classification, augmented with a custom classification head.

The design covers the model architecture, training strategy, optimization techniques, evaluation methodology, and deployment approach.

---

## 2. Model Architecture Overview

The system follows a **transfer learning paradigm**: a pre-trained BERT model is fine-tuned on the phishing email dataset to specialize it for the binary classification task.

```
┌─────────────────────────────────────────────────────────────────────┐
│                        INPUT PIPELINE                               │
│  Raw Email Text → Preprocessing → BERT Tokenizer → Input Tensors   │
└────────────────────────────┬────────────────────────────────────────┘
                             ↓
┌─────────────────────────────────────────────────────────────────────┐
│                   BERT ENCODER (Pre-trained)                        │
│  bert-base-uncased: 12 Transformer layers, 768 hidden units,        │
│  12 attention heads, 110M parameters                                │
│                                                                     │
│  Input: [CLS] token1 token2 ... tokenN [SEP]                        │
│  Output: Hidden states for all tokens (768-dim each)                │
└────────────────────────────┬────────────────────────────────────────┘
                             ↓
                   [CLS] Token Embedding
                    (768-dimensional)
                             ↓
┌─────────────────────────────────────────────────────────────────────┐
│                    CLASSIFICATION HEAD                              │
│  Linear(768 → 256) → ReLU → Dropout(0.3) →                        │
│  Linear(256 → 2) → Softmax                                         │
└────────────────────────────┬────────────────────────────────────────┘
                             ↓
                  Output: [P(Legitimate), P(Phishing)]
                             ↓
                  Prediction: argmax → 0 or 1
```

---

## 3. Model Components

### 3.1 BERT Encoder

| Property | Value |
|---|---|
| **Model Name** | `bert-base-uncased` |
| **Architecture** | 12 Transformer Encoder Layers |
| **Hidden Size** | 768 |
| **Attention Heads** | 12 |
| **Feed-Forward Size** | 3072 |
| **Max Sequence Length** | 128 tokens |
| **Vocabulary Size** | 30,522 |
| **Total Parameters** | ~110 million |
| **Pre-training Tasks** | Masked Language Modeling (MLM) + Next Sentence Prediction (NSP) |
| **Fine-tuning Strategy** | All layers unfrozen (full fine-tuning) |

**Rationale for `bert-base-uncased`:**
- Well-established baseline with extensive community support.
- Lowercase tokenization is appropriate since email casing is normalized.
- Balance between computational efficiency and high performance.

### 3.2 Tokenizer Configuration

```python
BertTokenizer.from_pretrained('bert-base-uncased')
Parameters:
  - max_length     = 128
  - padding        = 'max_length'
  - truncation     = True
  - return_tensors = 'pt'
```

### 3.3 Custom Classification Head

The [CLS] token output from BERT's last hidden layer is passed through a custom classifier:

```
Linear(in=768, out=256)
  → BatchNorm / LayerNorm
  → ReLU Activation
  → Dropout(p=0.3)       ← Regularization to prevent overfitting
  → Linear(in=256, out=2)
  → Softmax              ← Outputs probability distribution over 2 classes
```

- **Dropout rate:** 0.3 (prevents overfitting on training data)
- **Output size:** 2 (Legitimate, Phishing)
- **Final activation:** Softmax (for probability scores)

---

## 4. Loss Function

**Cross-Entropy Loss** (Binary Cross-Entropy for 2-class case):

```
Loss = -[y · log(p) + (1 - y) · log(1 - p)]
```

Where:
- `y` = true label (0 or 1)
- `p` = predicted probability of phishing

**Class Weighting:** If dataset is imbalanced, class weights are applied:
```python
torch.nn.CrossEntropyLoss(weight=class_weights)
```

---

## 5. Optimization Strategy

### 5.1 Optimizer

**AdamW (Adam with Weight Decay)**:
- Combines adaptive learning rates with decoupled weight regularization.
- Recommended for fine-tuning transformer models.

```python
optimizer = AdamW(
    model.parameters(),
    lr=2e-5,          # Learning rate
    weight_decay=0.01  # Weight decay for regularization
)
```

### 5.2 Learning Rate Scheduler

**Linear Warmup with Decay:**
```python
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps   = 0.1 * total_steps,  # 10% warmup
    num_training_steps = total_steps
)
```

This prevents large gradient updates at the start of training (warmup), then linearly decreases the learning rate.

### 5.3 Hyperparameters

| Hyperparameter | Value |
|---|---|
| **Learning Rate** | 2e-5 |
| **Batch Size** | 16 or 32 |
| **Epochs** | 4 |
| **Max Sequence Length** | 128 |
| **Dropout Rate** | 0.3 |
| **Weight Decay** | 0.01 |
| **Warmup Steps** | 10% of total training steps |
| **Gradient Clipping** | max_norm = 1.0 |

---

## 6. Training Pipeline Design

```
Dataset Loading (pandas CSV)
         ↓
Exploratory Data Analysis
         ↓
Data Preprocessing (text cleaning, normalization)
         ↓
Stratified Train/Validation/Test Split (70/15/15)
         ↓
BERT Tokenization → PyTorch Dataset → DataLoader
         ↓
Model Initialization (BertForSequenceClassification + Custom Head)
         ↓
Training Loop:
  For each epoch:
    For each batch:
      1. Forward Pass
      2. Compute Cross-Entropy Loss
      3. Backpropagation
      4. Gradient Clipping (max_norm=1.0)
      5. Optimizer Step (AdamW)
      6. Scheduler Step
    Validate on Validation Set → Log Metrics
    Early Stopping if validation loss stops improving (patience=2)
         ↓
Final Evaluation on Test Set
         ↓
Model Saving (state_dict + tokenizer)
         ↓
Inference / Deployment
```

### 6.1 Early Stopping

To prevent overfitting, **early stopping** is implemented:
- Monitor: **Validation Loss**
- Patience: **2 epochs** (training stops if val loss does not improve for 2 consecutive epochs)
- Restore best model weights upon stopping.

---

## 7. Dataset Design

### 7.1 PyTorch Dataset Class

```python
class PhishingDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)
```

### 7.2 DataLoader Configuration

```python
DataLoader(dataset, batch_size=16, shuffle=True, num_workers=2)
```

---

## 8. Model Evaluation Design

### 8.1 Evaluation Metrics

| Metric | Formula | Importance |
|---|---|---|
| **Accuracy** | (TP + TN) / Total | Overall correctness |
| **Precision** | TP / (TP + FP) | Avoid false alarms |
| **Recall (Sensitivity)** | TP / (TP + FN) | Detect all phishing emails |
| **F1-Score** | 2 × (P × R) / (P + R) | Balance precision & recall |
| **ROC-AUC Score** | Area under ROC curve | Discrimination ability |
| **Confusion Matrix** | TP, TN, FP, FN breakdown | Detailed error analysis |

> **Note:** Recall is prioritized over precision for this task — missing a phishing email (False Negative) is more dangerous than incorrectly flagging a legitimate email (False Positive).

### 8.2 Validation Strategy

- **Hold-out validation:** 15% of data reserved for validation during training.
- **Test set evaluation:** Final unbiased evaluation on 15% test split (never seen during training or validation).

---

## 9. Technology Stack

| Component | Technology |
|---|---|
| **Deep Learning Framework** | PyTorch |
| **Transformer Library** | HuggingFace Transformers |
| **Data Processing** | pandas, NumPy |
| **Text Processing** | NLTK, regex, BeautifulSoup |
| **Model Evaluation** | scikit-learn |
| **Visualization** | matplotlib, seaborn |
| **Development Environment** | Jupyter Notebook / VS Code |
| **Hardware** | GPU (CUDA-enabled) / Google Colab |
| **Model Serialization** | `torch.save()` / `model.save_pretrained()` |

---

## 10. Model Deployment Design

After training, the model will be deployed as an inference engine:

### 10.1 Saving the Model

```python
model.save_pretrained('./phishing_bert_model')
tokenizer.save_pretrained('./phishing_bert_model')
```

### 10.2 Inference Function

```python
def predict_phishing(email_text, model, tokenizer, device):
    encoding = tokenizer(email_text, return_tensors='pt',
                         max_length=128, truncation=True, padding='max_length')
    encoding = {k: v.to(device) for k, v in encoding.items()}
    with torch.no_grad():
        outputs = model(**encoding)
    logits = outputs.logits
    prediction = torch.argmax(logits, dim=1).item()
    return "Phishing" if prediction == 1 else "Legitimate"
```

### 10.3 Deployment Options

| Deployment Option | Description |
|---|---|
| **REST API (Flask/FastAPI)** | Expose model as HTTP endpoint for email gateway integration |
| **Email Plugin** | Browser/mail client plugin that scores emails in real-time |
| **Cloud Function** | Serverless deployment on AWS Lambda or Google Cloud Functions |
| **On-Premise** | Enterprise integration with internal email servers (Exchange, Postfix) |

---

## 11. Model Design Summary

| Design Aspect | Decision |
|---|---|
| **Base Model** | BERT (bert-base-uncased) |
| **Task Type** | Binary Sequence Classification |
| **Classifier Head** | Linear(768→256) → ReLU → Dropout → Linear(256→2) → Softmax |
| **Loss Function** | Cross-Entropy Loss (with class weighting if imbalanced) |
| **Optimizer** | AdamW (lr=2e-5, weight_decay=0.01) |
| **Scheduler** | Linear Warmup + Decay |
| **Epochs** | 4 (with early stopping) |
| **Batch Size** | 16 |
| **Max Token Length** | 128 |
| **Evaluation Priority** | Recall > F1 > Accuracy |
| **Framework** | PyTorch + HuggingFace Transformers |

---

## 12. Conclusion

The designed model leverages the powerful contextual language understanding of BERT, fine-tuned for the specific task of phishing email detection. The comprehensive training pipeline incorporates best practices in deep learning — including gradient clipping, learning rate scheduling, dropout regularization, and early stopping — to ensure robust, generalizable performance. This design forms the complete blueprint for the implementation described in CAT 1 and the full documentation in CAT 2.
