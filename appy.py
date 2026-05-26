from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import io

app = Flask(__name__)

model = tf.keras.models.load_model("modele_plante_final.h5")
IMG_SIZE = 128

@app.route("/", methods=["GET"])
def home():
    return "API Plante OK ✅"

@app.route("/predire", methods=["POST"])
def predire():
    if "image" not in request.files:
        return jsonify({"erreur": "Aucune image reçue"}), 400

    fichier = request.files["image"]
    img = Image.open(io.BytesIO(fichier.read())).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = float(model.predict(img_array)[0][0])

    if prediction >= 0.5:
        etat = "mauvaise_sante"
        confiance = round(prediction * 100, 2)
    else:
        etat = "bonne_sante"
        confiance = round((1 - prediction) * 100, 2)

    return jsonify({"etat": etat, "confiance": confiance})

if __name__ == "__main__":
    app.run()