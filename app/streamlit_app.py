import streamlit as st
import joblib

model = joblib.load('model/spam_classifier.pkl')

st.title('Spam Detector AI')

message = st.text_area('Enter message')

if st.button('Predict'):
    prediction = model.predict([message])[0]

    if prediction == 1:
        st.error('Spam Message')
    else:
        st.success('Not Spam')