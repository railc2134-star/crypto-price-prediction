LSTM Bitcoin Price Predictor

This project uses a Long Short-Term Memory (LSTM) neural network to predict Bitcoin closing prices based on historical time series data.

The model is trained on sequences of past closing prices to predict the next value in the series.

Overview

The goal of this project is to forecast short-term Bitcoin price movements using deep learning.

The model takes a sliding window of past prices and predicts the next closing price.

Dataset

The dataset consists of historical Bitcoin price data containing:
- Low price
- High price
- Close price

Only the closing price is used for prediction.

Preprocessing

- Closing prices are extracted from the dataset
- Data is converted into sequences of 30 time steps
- Each input sample contains 30 consecutive closing prices
- The target is the next closing price
- Data is normalized using training mean and standard deviation

Model Architecture

The model uses an LSTM-based neural network:

- LSTM layer with hidden state size of 64
- Fully connected layer with ReLU activation
- Dropout layer for regularization
- Final linear layer for regression output

Training

The model is trained using:
- Mean Squared Error loss function
- Adam optimizer

Training is performed for multiple epochs on the training dataset.

Evaluation

The model is evaluated using:
- Loss on test set
- Mean Absolute Error in real price scale
- Visual comparison between predicted and actual prices

Inference

After training, the model predicts the next Bitcoin closing price using the most recent 30 values from the dataset.
