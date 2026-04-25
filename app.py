from flask import Flask, render_template, request
import pickle
from pathlib import Path

from tensorflow.keras.models import load_model
from tensorflow.keras.layers import LSTM, Bidirectional, Embedding, Dense
from tensorflow.keras.preprocessing.sequence import pad_sequences


app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "rnn_model.h5"
TOKENIZER_PATH = BASE_DIR / "tokenizer.pickle"

# Load model with custom objects
try:
    model = load_model(
        str(MODEL_PATH),
        custom_objects={
            "LSTM": LSTM,
            "Bidirectional": Bidirectional,
            "Embedding": Embedding,
            "Dense": Dense
        },
        compile=False
    )
except Exception as exc:
    raise RuntimeError(f"Unable to load the trained model from {MODEL_PATH}") from exc

# Load tokenizer
try:
    with open(TOKENIZER_PATH, 'rb') as handle:
        tokenizer = pickle.load(handle)
except FileNotFoundError as exc:
    raise RuntimeError(f"Unable to load the tokenizer from {TOKENIZER_PATH}") from exc


@app.route('/')
def home():
    return render_template('home.html')


@app.route('/predict', methods=['POST'])
def predict():
    max_length = 200

    review = request.form['review']

    # Convert text to sequence
    enc = tokenizer.texts_to_sequences([review])

    # Padding
    enc = pad_sequences(enc, maxlen=max_length, padding='post')

    # Prediction
    prediction = model.predict(enc, verbose=0)

    # Convert probability to class (0 or 1)
    class1 = int(prediction[0][0] > 0.5)

    return render_template('result.html', prediction=class1)


if __name__ == '__main__':
    app.run(debug=True)