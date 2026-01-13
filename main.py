from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
import cv2
import joblib
from skimage.feature import hog, local_binary_pattern

app = FastAPI()

# Enable CORS so Next.js can communicate with this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Preprocessing and Models
scaler = joblib.load("saved_models/scaler.joblib")
pca = joblib.load("saved_models/pca.joblib")
le = joblib.load("saved_models/label_encoder.joblib")

# Pre-load models into memory for speed
models = {
    "cnn": tf.keras.models.load_model("saved_models/model_cnn.keras"),
    "mlp": tf.keras.models.load_model("saved_models/model_mlp.keras"),
    "rf": joblib.load("saved_models/model_rf.joblib"),
    "svm": joblib.load("saved_models/model_svm.joblib"),
    "lr": joblib.load("saved_models/model_lr.joblib"),
}

def extract_features(img):
    """Replicates the feature extraction from your Notebook Cell 7"""
    hog_feat = hog(img, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm='L2-Hys')
    lbp = local_binary_pattern(img, 24, 3, method='uniform')
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 27), range=(0, 26))
    lbp_hist = lbp_hist.astype('float') / (lbp_hist.sum() + 1e-6)
    return np.concatenate([hog_feat, lbp_hist]).reshape(1, -1)

@app.post("/predict")
async def predict(model_name: str = Form(...), file: UploadFile = File(...)):
    # Read the image from the request
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (48, 48))

    # Prediction Logic
    if model_name == "cnn":
        # CNN needs 4D input (batch, width, height, channel)
        prep = img.reshape(1, 48, 48, 1).astype('float32') / 255.0
        prediction = models["cnn"].predict(prep, verbose=0)
        idx = np.argmax(prediction)
    else:
        # Classical Models need HOG+LBP -> Scaler -> PCA
        feat = extract_features(img)
        feat_scaled = scaler.transform(feat)
        feat_pca = pca.transform(feat_scaled)
        
        if model_name == "mlp":
            prediction = models["mlp"].predict(feat_pca, verbose=0)
            idx = np.argmax(prediction)
        else:
            idx = models[model_name].predict(feat_pca)[0]

    return {
        "emotion": le.inverse_transform([idx])[0],
        "model_used": model_name
    }