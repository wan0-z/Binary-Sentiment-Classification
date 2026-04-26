Project Name: Multi-Model Sentiment Analysis on Movie Reviews Using PyTorch

Overview:
This project develops an advanced sentiment analysis system using PyTorch to classify movie reviews as positive or negative. It implements three models (LSTM, BERT, and Naive Bayes) for text processing, combining accuracy with interpretability for NLP applications.

--------------------------------------------------------------------------------------------------------------------------------------------------------
--------------------------------------------------------------------------------------------------------------------------------------------------------
File Descriptions

1. Report File

Please check Report.pdf

2. Data Files

imdb_processed.pth: Contains processed dataset, vocabulary (vocab), and maximum sequence length (max_len) calculated from data statistics.

3. Model Files

best_lstm_model_dynamic.pt: LSTM model with dynamic text truncation (preserving head and tail).

best_lstm_model-static.pt: LSTM model with static truncation (discarding excess text).

best_bert_model.pt: Fine-tuned BERT model weights.

best_naivebayes_model.pt: Optimized Naive Bayes model weights.

4. Dataset Split

Train:Val:Test = 8:1:1

--------------------------------------------------------------------------------------------------------------------------------------------------------
--------------------------------------------------------------------------------------------------------------------------------------------------------

How to Run

1. Environment Setup

Configure using base_environment.yml (Python 3.11.5):
conda env create -f base_environment.yml

2. Model Training & Prediction

Deployment: Run deployment.py and enter your text at "Enter your review text:" for real-time predictions with confidence scores.

Training:

Execute BERT.ipynb to generate best_bert_model.pt.

Execute LSTM.ipynb for best_lstm_model_dynamic.pt.

Execute Naive Bayes.ipynb for best_naivebayes_model.pt.

Custom Testing: Modify sample_text in each IPYNB file's final section.

3. Data Processing

Run data_process.ipynb for raw data cleaning and preprocessing.

