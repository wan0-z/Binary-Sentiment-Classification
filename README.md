# Multi-Model Sentiment Analysis on Movie Reviews Using PyTorch

## Overview

This project develops a sentiment analysis system for binary classification of movie reviews as **positive** or **negative**.

The project implements and compares three models for text classification:

- LSTM
- BERT
- Naive Bayes

The system supports model training, evaluation, and real-time sentiment prediction with confidence scores. It combines deep learning and traditional machine learning approaches to compare classification performance and interpretability in NLP applications.

---

## Project Structure

### 1. Report

Please refer to:

```text
Report.pdf
```

for the full semester project report, including detailed methodology, experiments, figures, and analysis.

---

### 2. Data Files

```text
imdb_processed.pth
```

This file contains:

- Processed IMDB dataset
- Vocabulary dictionary
- Maximum sequence length `max_len` calculated from dataset statistics

---

### 3. Model Files

```text
best_lstm_model_dynamic.pt
```

LSTM model with dynamic text truncation, preserving both the beginning and ending parts of long reviews.

```text
best_lstm_model_static.pt
```

LSTM model with static truncation, discarding excess text beyond the maximum sequence length.

```text
best_bert_model.pth
```

Fine-tuned BERT model weights.

```text
best_naivebayes_model.pt
```

Optimized Naive Bayes model weights.

---

## Dataset Split

The dataset is split into training, validation, and test sets with the following ratio:

```text
Train : Validation : Test = 8 : 1 : 1
```

---

## Methodology

### Data Preparation

The original preprocessing pipeline did not produce satisfactory model performance, so the data processing strategy was improved.

| Preprocessing Item | Before | After |
|---|---|---|
| Vocabulary Size | 10,000 | Built from most frequent words |
| Maximum Input Length | 200 | Defined by the 95th percentile |
| Sentiment Symbols | Removed | Retained |
| HTML Labels and URLs | Not processed | Processed |
| Stopwords | All removed | Important stopwords retained |
| Lemmatization | Only for nouns | Based on part-of-speech |
| Numbers | Not processed | Replaced with `<NUM>` tag |
| Abbreviations | Not processed | Processed |
| Special Vocabulary | `<PAD>` | `<PAD>`, `<UNK>` |

The final processed dataset is saved as:

```text
imdb_processed.pth
```

---

### LSTM Model

Two LSTM-based strategies were implemented and compared:

1. **Static truncation**  
   Each review is truncated to a fixed maximum length. Reviews shorter than the maximum length are padded with zeros.

2. **Dynamic truncation**  
   If a review exceeds the maximum length, the model preserves both the beginning and ending parts of the review, since the conclusion of a review often contains important sentiment information. Shorter reviews are padded as needed.

During experimentation, weight decay was avoided for LSTM training. Applying weight decay caused the loss to remain close to `log(2)`, which indicates near-random binary classification. This is likely because weight decay interferes with the LSTM memory mechanism and can impair long-range dependency learning.

Instead of weight decay, **early stopping** was used to reduce overfitting while preserving the LSTM memory mechanism.

#### LSTM Model Settings

| Parameter | Value |
|---|---|
| Learning Rate | 0.001 |
| Batch Size | 32 |
| Embedding Dimension | 128 |
| Hidden Dimension | 64 |
| Early Stop Patience | 5 |
| Maximum Epochs | 30 |

#### LSTM Results

| Model | Saved Path | Test Loss | Test Accuracy | Best Model Epoch |
|---|---|---:|---:|---:|
| LSTM Static Truncation | `best_lstm_model_static.pt` | 0.4101 | 88.20% | 22 |
| LSTM Dynamic Truncation | `best_lstm_model_dynamic.pt` | 0.3444 | 89.76% | 6 |

Dynamic truncation achieved faster convergence and better final accuracy than static truncation under the same model settings.

---

### BERT Model

The BERT-based sentiment classifier uses transfer learning. A pretrained BERT model is combined with additional classification layers and fine-tuned for binary sentiment classification.

Initially, `bert-base-uncased` was tested. However, fine-tuning all parameters of BERT-base and the classifier required approximately 12 hours per epoch. Freezing most BERT layers and training only the final layers reduced the training time to around 5 hours per epoch, but the computational cost remained high.

To balance performance and computational efficiency, a smaller BERT variant was selected.

#### BERT Model Size Comparison

| BERT Model | HuggingFace ID | Parameters | Transformer Layers |
|---|---|---:|---:|
| BERT-Tiny | `prajjwal1/bert-tiny` | 4.4M | 2 |
| BERT-Mini | `prajjwal1/bert-mini` | 11M | 4 |
| BERT-Small | `prajjwal1/bert-small` | 29M | 4 |
| DistilBERT | `distilbert-base-uncased` | 66M | 6 |
| BERT-Base | `bert-base-uncased` | 110M | 12 |

The final implementation used **BERT-Mini**, with a two-layer classifier and the last transformer layer set as trainable.

#### BERT Results by Dataset Size

| Dataset Size | Accuracy | Loss | F1 Score | AUC |
|---:|---:|---:|---:|---:|
| 4,000 | 80.00% | 0.4160 | 80.49% | 89.97% |
| 40,000 | 85.85% | 0.3351 | 86.37% | 93.38% |

As the training dataset size increased, the BERT model's performance improved significantly. The best BERT model is saved as:

```text
best_bert_model.pth
```

---

### Naive Bayes Model

The Naive Bayes model estimates the posterior probability of a sentiment class given the words in a review, based on the assumption that words are conditionally independent given the class.

In this project, TF-IDF values are used as statistical features. TF-IDF reflects how important a word is within a document and across the corpus:

- **TF** measures how often a word appears in a document.
- **IDF** measures how unique or informative a word is across all documents.

The Naive Bayes model wrapper simulates Naive Bayes logic in a neural-network-style structure:

- `self.embedding` assigns each word a scalar weight, similar to a log-probability contribution.
- Mean pooling approximates aggregated word-level evidence.
- Fully connected layers map the pooled representation to a positive or negative sentiment probability.

A Spearman rank correlation analysis showed a moderate positive correlation between TF-IDF values and learned embedding weights:

```text
ρ = 0.472, p < 0.001
```

This suggests that the model partially relies on statistical word importance while also learning additional task-specific feature weights.

---

## Final Model Comparison

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| LSTM | 89.76% | 89.11% | 90.67% | 89.88% | 96.00% |
| BERT | 85.85% | 86.37% | 83.06% | 89.97% | 93.38% |
| Naive Bayes | 89.18% | 89.45% | 88.92% | 89.18% | 95.54% |

---

## Model Strengths and Limitations

### LSTM

The LSTM model achieved the highest accuracy among the three models. It showed strong performance in processing long sequences and benefited from dynamic truncation.

**Strengths**

- Best overall accuracy
- Good ability to model sequential dependencies
- Faster convergence with dynamic truncation

**Limitations**

- Lower interpretability compared with Naive Bayes
- Sensitive to regularization strategies
- Strong weight decay can disrupt memory and gradient flow

---

### BERT

The BERT model provides a convenient transfer-learning approach using a pretrained language model and fine-tuned classification layers.

**Strengths**

- Strong contextual language representation
- Easy to adapt through fine-tuning
- Benefits significantly from larger training datasets

**Limitations**

- Higher computational cost
- Longer training time
- Greater GPU memory demand
- Even smaller BERT variants are heavier than LSTM and Naive Bayes

---

### Naive Bayes

The Naive Bayes model performed competitively while remaining highly efficient and interpretable.

**Strengths**

- Very fast training
- Strong interpretability
- Effective use of statistical text features such as TF-IDF
- Competitive accuracy compared with deep learning models

**Limitations**

- Cannot capture word order
- Cannot model contextual relationships between words
- Relies heavily on feature engineering and statistical assumptions

---

## Environment Setup

The project environment can be created using the provided Conda environment file.

```bash
conda env create -f base_environment.yml
```

The environment is based on:

```text
Python 3.11.5
```

After creating the environment, activate it with:

```bash
conda activate <environment_name>
```

Replace `<environment_name>` with the name specified in `base_environment.yml`.

---

## Data Processing

To clean and preprocess the raw dataset, run:

```text
data_process.ipynb
```

This notebook generates the processed dataset file:

```text
imdb_processed.pth
```

---

## Model Training

### BERT

Run the following notebook to train and save the BERT model:

```text
BERT.ipynb
```

Output:

```text
best_bert_model.pth
```

---

### LSTM

Run the following notebook to train and save the LSTM model:

```text
LSTM.ipynb
```

Output:

```text
best_lstm_model_dynamic.pt
```

or

```text
best_lstm_model_static.pt
```

depending on the truncation strategy used.

---

### Naive Bayes

Run the following notebook to train and save the Naive Bayes model:

```text
Naive Bayes.ipynb
```

Output:

```text
best_naivebayes_model.pt
```

---

## Real-Time Prediction

To run real-time sentiment prediction, execute:

```bash
python deployment.py
```

Then enter a movie review when prompted:

```text
Enter your review text:
```

The system will return:

- Predicted sentiment label
- Confidence score

---

## Custom Testing

To test custom movie reviews manually, modify the `sample_text` variable in the final section of each model notebook:

- `BERT.ipynb`
- `LSTM.ipynb`
- `Naive Bayes.ipynb`

---

## Models Implemented

| Model | Description |
|---|---|
| LSTM | Recurrent neural network model for sequential text representation |
| BERT | Transformer-based language model fine-tuned for sentiment classification |
| Naive Bayes | Traditional machine learning baseline for text classification |

---

## Key Features

- Binary sentiment classification of movie reviews
- Implementation and comparison of LSTM, BERT, and Naive Bayes models
- Improved text preprocessing pipeline
- Static and dynamic truncation strategies for LSTM
- Transfer learning with BERT-Mini
- TF-IDF-based Naive Bayes modeling and interpretability analysis
- Real-time prediction with confidence scores
- Modular notebooks for preprocessing, training, testing, and evaluation

---

## Task

The main task of this project is:

```text
Binary sentiment classification on movie reviews
```

The output labels are:

```text
Positive
Negative
```
