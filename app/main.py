from fastapi import FastAPI
from pydantic import BaseModel
import joblib

# Load model
model = joblib.load('model/spam_classifier.pkl')

# Create app
app = FastAPI()

# Request schema
class Message(BaseModel):
    text: str

# Root route
@app.get('/')
def home():
    return {'message': 'Spam Detection API Running'}

# Prediction route
@app.post('/predict')
def predict(message: Message):
    prediction = model.predict([message.text])[0]

    result = 'Spam' if prediction == 1 else 'Not Spam'

    return {
        'input': message.text,
        'prediction': result
    }