import os
import time
import tempfile
import joblib
import librosa
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# Load model and scaler once at startup
model = tf.keras.models.load_model("mimii_fault_ann.keras")
scaler = joblib.load("scaler.pkl")


def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=16000, mono=True)
    y, _ = librosa.effects.trim(y, top_db=30)
    if np.max(np.abs(y)) > 0:
        y = y / np.max(np.abs(y))

    # 20 MFCCs (40 features: 20 means + 20 stds)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_mean = np.mean(mfccs, axis=1)
    mfcc_std = np.std(mfccs, axis=1)

    # Energy & Spectral features (10 features: 5 means + 5 stds)
    rms = librosa.feature.rms(y=y)
    zcr = librosa.feature.zero_crossing_rate(y=y)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)

    extra_features = np.array([
        np.mean(rms), np.std(rms),
        np.mean(zcr), np.std(zcr),
        np.mean(centroid), np.std(centroid),
        np.mean(bandwidth), np.std(bandwidth),
        np.mean(rolloff), np.std(rolloff)
    ])

    features = np.concatenate([mfcc_mean, mfcc_std, extra_features])
    return features.reshape(1, -1)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file uploaded"}), 400

    file = request.files["audio"]
    if file.filename == "" or not file.filename.lower().endswith(".wav"):
        return jsonify({"error": "Please upload a valid .wav file"}), 400

    # Save temporarily so librosa can read it cleanly
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        file.save(tmp.name)
        temp_path = tmp.name

    try:
        features = extract_features(temp_path)
        features_scaled = scaler.transform(features)

        start = time.perf_counter()
        prob = float(model.predict(features_scaled, verbose=0)[0][0])
        inference_ms = round((time.perf_counter() - start) * 1000, 2)

        is_abnormal = prob > 0.5
        confidence = prob if is_abnormal else (1.0 - prob)

        return jsonify({
            "prediction": "Abnormal (Fault Detected)" if is_abnormal else "Normal",
            "is_abnormal": is_abnormal,
            "confidence": round(confidence * 100, 2),
            "fault_probability": round(prob * 100, 2),
            "inference_ms": inference_ms
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


if __name__ == "__main__":
    app.run(debug=True)