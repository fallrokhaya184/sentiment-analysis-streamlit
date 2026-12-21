```python
import streamlit as st
import pickle
import tensorflow as tf
import re
from tensorflow.keras.preprocessing.sequence import pad_sequences

@st.cache_resource
def load_model_and_tokenizer():
    model = tf.keras.models.load_model("BidirectionalLSTM.keras")
    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer

model, tokenizer = load_model_and_tokenizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

st.title("Analyse des sentiments")
st.write("Analysez le sentiment d'un tweet avec notre modèle Deep Learning.")

tweet = st.text_area("Saisissez votre tweet :")

if st.button("Analyser"):
    if tweet.strip():
        cleaned = clean_text(tweet)
        sequence = tokenizer.texts_to_sequences([cleaned])
        padded = pad_sequences(sequence, maxlen=29)

        st.write("Tweet nettoyé :", cleaned)
        st.write("Séquence :", sequence)

        prediction = model.predict(padded, verbose=0)[0][0]
        st.write("Score prédit :", float(prediction))

        if prediction >= 0.5:
            st.success("Sentiment positif 😊")
        else:
            st.error("Sentiment négatif 😞")
    else:
        st.warning("Veuillez saisir un tweet.")
```
