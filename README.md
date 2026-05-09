# English-to-Urdu Transformer Translation Model

A PyTorch-based Sequence-to-Sequence (Seq2Seq) Transformer built from scratch to translate English text into Urdu. The model is optimized to prevent overfitting using modern training dynamics and regularization techniques.

## Features

- **Custom Transformer Architecture:** Built using PyTorch's `nn.Transformer` components with masked multi-head attention.
- **Optimized Training:** Uses the **AdamW** optimizer paired with a **OneCycleLR** learning rate scheduler for stable warmup and cosine decay.
- **Robust Regularization:** Implements label smoothing (0.1), weight decay (0.01), gradient clipping (max norm 1.0), and a dropout of 0.3 to prevent memorization.
- **Automated Checkpointing:** Tracks validation loss and implements early stopping with a patience of 5 epochs, automatically saving the best-performing weights.

## Training

The training loop evaluates both Loss and Perplexity (PPL) at the end of every epoch. Due to label smoothing, PPL is used primarily as a relative metric to track learning progress over time. Checkpoints are saved whenever the validation loss achieves a new minimum.

## Comparison with seq2seq LSTM

Trained an sequence to sequence LSTM to compare the validation loss, perplexity and training time per epoch. The transformer acheived better results than LSTM.

## Chatbot Style UI

Built a chatgpt stlye UI for English to Urdu translation using streamlit.
