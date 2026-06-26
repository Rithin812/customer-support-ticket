# Customer Support Ticket Classification using Bidirectional LSTM

Automatically classify incoming customer support tickets into one of 10
departments/categories using a Word2Vec + Bidirectional LSTM deep learning
pipeline — built to simulate a real-world Helpdesk Automation System that
routes tickets without manual triage.

This project mirrors the structure, coding style, and modeling approach of
an existing fake-news classification notebook (Word2Vec embeddings feeding
a Bidirectional LSTM), adapted from binary classification to 10-class
ticket routing.

---

## Problem Statement

Given the subject and description of a customer support ticket, predict
which of the following categories it belongs to:

- Billing
- Technical Support
- Account Management
- Refund
- Shipping
- Login Issues
- Product Inquiry
- Complaint
- Feature Request
- General Query

---

## Dataset

**`customer_support_tickets.csv`** — 15,000 synthetically generated but
realistic customer support tickets.

A live Kaggle search was performed for an existing customer-support-ticket
dataset (several exist, e.g. `tobiasbueck/multilingual-customer-support-tickets`,
`suraj520/customer-support-ticket-dataset`). Rather than depending on the
Kaggle API/credentials to make this notebook runnable out-of-the-box for
anyone, a synthetic generator (`generate_dataset.py`) was used instead, as
permitted by the brief. It produces realistic ticket text using categorized
templates with randomized customer names, order IDs, dollar amounts, and
day counts, plus a realistic Priority skew per category (e.g. Complaints
lean Critical/High, Feature Requests lean Low).

| Column | Description |
|---|---|
| `Ticket_ID` | Unique identifier, e.g. `TKT000001` |
| `Subject` | Short ticket subject line |
| `Description` | Full customer message |
| `Category` | Target label (10 classes) |
| `Priority` | Low / Medium / High / Critical |
| `Created_Date` | Ticket creation date (2024–2026) |

**Honest caveat:** Because the descriptions are generated from a fixed set
of templates per category, the vocabulary is highly separable and the
model reaches ~100% validation accuracy within 1–2 epochs (visible in the
notebook's confusion matrix and training curves). This is expected for
templated synthetic text and is **not** representative of how the model
would perform on messy, free-form real-world tickets — categories like
Billing/Refund/Complaint would normally overlap far more in vocabulary.
If you swap in a real-world ticket dataset, expect accuracy to drop to a
more realistic 80–92% range, with genuine confusion between adjacent
categories.

---

## Project Structure

```
customer_support_ticket_classification.ipynb   # Main notebook (fully executed)
customer_support_tickets.csv                    # Generated dataset (15,000 rows)
generate_dataset.py                             # Synthetic dataset generator
customer_support_model.keras                    # Trained Bi-LSTM model
tokenizer.pkl                                   # Fitted Keras Tokenizer
label_encoder.pkl                               # Fitted sklearn LabelEncoder
stopwords.pkl                                   # Stopword set used in preprocessing
config.json                                     # MAX_LEN and embedding_dim
requirements.txt                                # Python dependencies
README.md                                       # This file
```

---

## Notebook Sections

1. Load & Clean Data
2. Exploratory Data Analysis (countplot, pie chart, priority distribution,
   description-length histogram, WordCloud, category x priority heatmap)
3. Text Preprocessing (lowercase, regex clean, stopword removal, tokenize)
4. Train Word2Vec (custom embeddings on ticket vocabulary)
5. Build Embedding Matrix (Word2Vec -> Keras Embedding weights)
6. Label Encoding (`LabelEncoder` on `Category`)
7. Prepare Sequences (Tokenizer + padding)
8. Train/Test Split (stratified)
9. Build Bidirectional LSTM Architecture
10. Train with EarlyStopping callback
11. Evaluate (loss/accuracy, classification report, confusion matrix,
    accuracy/loss curves)
12. Save Model, Tokenizer, Label Encoder, Stopwords, Config
13. Prediction Function + Test on Sample Tickets
14. Deployment Preparation (reload all artifacts from disk and verify
    end-to-end inference)

---

## Model Architecture

```
Embedding (Word2Vec-initialized, trainable)
    |
Bidirectional LSTM (128 units, dropout=0.3, recurrent_dropout=0.2)
    |
Dropout (0.4)
    |
Dense (10 units, softmax)
```

- **Optimizer:** Adam
- **Loss:** Sparse categorical cross-entropy (multi-class)
- **Callback:** EarlyStopping on `val_loss` (patience=2, restores best weights)

---

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook customer_support_ticket_classification.ipynb
```

Run all cells top to bottom -- the notebook is self-contained and will:
1. Generate/read the dataset
2. Run EDA and preprocessing
3. Train Word2Vec + the Bi-LSTM classifier
4. Evaluate and visualize results
5. Save all model artifacts
6. Reload them from disk and confirm inference works end-to-end

---

## Using the Trained Model for Inference

```python
import pickle, json, re
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

model = load_model('customer_support_model.keras')
tokenizer = pickle.load(open('tokenizer.pkl', 'rb'))
label_encoder = pickle.load(open('label_encoder.pkl', 'rb'))
stop_words = pickle.load(open('stopwords.pkl', 'rb'))
config = json.load(open('config.json'))

def predict_ticket_category(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = [w for w in text.split() if w not in stop_words]
    seq = tokenizer.texts_to_sequences([tokens])
    padded = pad_sequences(seq, maxlen=config['MAX_LEN'], padding='pre', truncating='post')
    probs = model.predict(padded, verbose=0)[0]
    idx = probs.argmax()
    return label_encoder.inverse_transform([idx])[0], probs[idx]

category, confidence = predict_ticket_category(
    "My order hasn't arrived and tracking shows no updates for a week."
)
print(category, confidence)
```
