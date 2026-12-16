Model Testing and Evaluation

The sentiment analysis model is evaluated using the IMDB Movie Reviews dataset, consisting of 50,000 labeled movie reviews divided into training and testing datasets.

1. Testing Methodology

The dataset is divided into three subsets:

Dataset	Number of Reviews	Purpose
Training	15,000	Train the neural network
Validation	10,000	Monitor model performance during training
Testing	25,000	Evaluate performance on unseen reviews

2. Model Evaluation Metrics

The model is evaluated using the following metrics:

* Accuracy: Measures the percentage of correctly classified reviews.
* Binary Crossentropy Loss: Measures the difference between predicted sentiment probabilities and actual labels.
* Validation Accuracy: Measures how well the model generalizes to unseen validation data.
* Validation Loss: Helps identify potential overfitting during training.

3. Prediction Testing

The trained model accepts a numerical representation of a movie review and predicts its sentiment.

Example:

test_review = test_data[0]
prediction = model.predict(
    np.array([test_review]),
    verbose=0
)
predicted_sentiment = "Positive" if prediction[0][0] >= 0.5 else "Negative"
actual_sentiment = "Positive" if test_labels[0] == 1 else "Negative"
print("Predicted Sentiment:", predicted_sentiment)
print("Prediction Confidence:", round(float(prediction[0][0]), 4))
print("Actual Sentiment:", actual_sentiment)

4. Performance Visualization

Training and validation performance are visualized using Matplotlib.

Two graphs are generated:

* Training vs. Validation Loss
* Training vs. Validation Accuracy

These visualizations help assess model convergence, generalization, and potential overfitting.

5. Reproducibility

To reproduce the experiment:

1. Install TensorFlow, NumPy, and Matplotlib.
2. Load the IMDB dataset with the top 10,000 most frequent words.
3. Preprocess reviews using padding and truncation to a maximum length of 256.
4. Build and compile the neural network.
5. Train the model using the training dataset.
6. Evaluate the trained model using the independent test dataset.

Note: Actual test accuracy and loss should be recorded from the model evaluation output after training.
