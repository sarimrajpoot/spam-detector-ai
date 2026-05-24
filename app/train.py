import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
_df = pd.read_csv('data/spam.csv', encoding='latin-1')

# Keep useful columns
_df = _df[['v1', 'v2']]
_df.columns = ['label', 'message']

# Convert labels
_df['label'] = _df['label'].map({'ham': 0, 'spam': 1})

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    _df['message'],
    _df['label'],
    test_size=0.2,
    random_state=42
)

# Create pipeline
model = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('classifier', LogisticRegression())
])

# Train model
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)
print(f'Accuracy: {accuracy}')

# Save model
joblib.dump(model, 'model/spam_classifier.pkl')

print('Model saved successfully!')