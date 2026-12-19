# Sentiment Analysis: LSTM vs GRU vs BiLSTM

Compares three recurrent architectures on a three-class sentiment task with about 241,000 comments. All three models share the same tokenizer, embedding size, dropout and training callbacks, so the comparison isolates the recurrent layer.

## Results

Scores on a stratified 20% test set of 48,186 comments (weighted averages):

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **GRU** | **0.845** | **0.846** | **0.845** | **0.845** |
| BiLSTM | 0.839 | 0.839 | 0.839 | 0.838 |
| LSTM | 0.835 | 0.837 | 0.835 | 0.835 |

- GRU scores slightly higher than LSTM and BiLSTM, with fewer parameters than either.
- The three models are within one point of each other, so the architecture matters less here than the data and preprocessing.
- Class 0 is the hardest class for LSTM and GRU (F1 0.77 and 0.79). It is also the smallest class.

## Approach

1. **Cleaning:** removed empty comments (217), URLs and @mentions.
2. **Split:** stratified 80/20 train/test split, with 10% of the training set used for validation.
3. **Text to sequences:** Keras tokenizer with a 50,000-word vocabulary and an `<OOV>` token, padded or truncated to 40 tokens.
4. **Models:** embedding (100 dimensions) → spatial dropout 0.2 → LSTM, GRU or bidirectional LSTM (128 units) → dropout 0.3 → dense 64 → softmax over 3 classes.
5. **Training:** Adam, batch size 256, up to 15 epochs, early stopping on validation loss (patience 3) and learning-rate halving on plateaus.

## Dataset

[Sentiment Analysis Dataset](https://www.kaggle.com/datasets/abdelmalekeladjelet/sentiment-analysis-dataset) on Kaggle: 241,145 comments labelled 0, 1 or 2. The class sizes are 103,046 (2), 82,777 (1) and 55,105 (0). The notebook downloads it with `kagglehub`. See the dataset page for what each label means.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook sentiment_lstm_gru_bilstm.ipynb
```

A GPU runtime (for example Colab) is recommended. Each model trains in a few minutes on a GPU.

## Author

Rawda Khaled Mohamed · [GitHub](https://github.com/Rawda-Sharaf) · [LinkedIn](https://www.linkedin.com/in/rawda-khaled-sharaf)
