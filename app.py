
# Flask backend — loads the serialized model + metadata and serves predictions.
import io
import json
import os

import numpy as np
from flask import Flask, jsonify, request
from PIL import Image
from tensorflow.keras.models import load_model

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'best_model.keras')
METADATA_PATH = os.path.join(os.path.dirname(__file__), 'metadata.json')

pneumonia_api = Flask('pneumonia_api')

print('Loading model from', MODEL_PATH)
model = load_model(MODEL_PATH)

with open(METADATA_PATH) as f:
    metadata = json.load(f)

IMG_SIZE = metadata['img_size']
THRESHOLD = metadata['clinical_threshold']
LABEL_SCHEME = metadata['label_scheme']  # {"0": "Normal", "1": "Pneumonia"}

print('Model:', metadata['model_name'], '| threshold:', THRESHOLD, '| img_size:', IMG_SIZE)


def preprocess(image_bytes):
    # Grayscale, single channel — matches the notebook's model input; RGB
    # channel-replication happens INSIDE the model, not here.
    image = Image.open(io.BytesIO(image_bytes)).convert('L').resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(image, dtype='float32') / 255.0
    return arr.reshape(1, IMG_SIZE, IMG_SIZE, 1)


@pneumonia_api.get('/')
def home():
    return 'Welcome to the Pneumonia Detection API!'


@pneumonia_api.get('/health')
def health():
    return jsonify({'status': 'ok', 'model': metadata['model_name']})


@pneumonia_api.post('/v1/predict')
def predict():
    # Multipart file upload — matches what the Streamlit frontend's file_uploader sends
    # (requests.post(..., files={'image': ...})). A previous draft had this endpoint
    # expecting a JSON base64 body instead, which didn't match the frontend at all —
    # fixed here so the two services actually agree on the wire format.
    if 'image' not in request.files:
        return jsonify({'error': "expected a multipart file upload under the 'image' field"}), 400

    try:
        image_bytes = request.files['image'].read()
        input_arr = preprocess(image_bytes)
    except Exception as exc:  # noqa: BLE001 — surface the error instead of a bare 500
        return jsonify({'error': f'could not read image: {exc}'}), 400

    prob_pneumonia = float(model.predict(input_arr, verbose=0)[0][0])
    predicted_label = LABEL_SCHEME['1'] if prob_pneumonia >= THRESHOLD else LABEL_SCHEME['0']
    confidence = prob_pneumonia if predicted_label == LABEL_SCHEME['1'] else 1 - prob_pneumonia

    return jsonify({
        'predicted_label': predicted_label,
        'probability_pneumonia': prob_pneumonia,
        'confidence': confidence,
        'threshold_used': THRESHOLD,
        'model_name': metadata['model_name'],
    })


if __name__ == '__main__':
    pneumonia_api.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)))
