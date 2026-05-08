"""
Amphibian Presence ML API
Dataset: Amphibian dataset — target: Tree frog (0/1)
Modelos: mlp_model.pkl, logistic_model.pkl, scaler.pkl
Deploy: Render.com
"""

import os
import pickle
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

BASE = os.path.dirname(os.path.abspath(__file__))

def load_pkl(name):
    path = os.path.join(BASE, name)
    with open(path, "rb") as f:
        return pickle.load(f)

# ── Cargar modelos y scaler ───────────────────────────────────────────────────
mlp_model      = load_pkl("mlp_model.pkl")
logistic_model = load_pkl("logistic_model.pkl")
scaler         = load_pkl("scaler.pkl")

print("✅ Modelos cargados")
print("   MLP clases:      ", mlp_model.classes_)
print("   Logistic clases: ", logistic_model.classes_)

# Orden exacto de columnas tras pd.get_dummies() en el entrenamiento
FEATURE_COLS = [
    'ID', 'SR', 'NR', 'TR', 'VR', 'SUR1', 'SUR2', 'SUR3',
    'UR', 'FR', 'OR', 'RR', 'BR', 'MR', 'CR',
    'Green frogs', 'Brown frogs', 'Common toad', 'Fire-bellied toad',
    'Common newt', 'Great crested newt',
    'Motorway_A1', 'Motorway_S52'
]

# ── Encoding ──────────────────────────────────────────────────────────────────

def encode(data: dict) -> np.ndarray:
    motorway = str(data.get('Motorway', 'A1')).strip()
    row = {
        'ID':                  float(data.get('ID', 1)),
        'SR':                  float(data.get('SR', 0)),
        'NR':                  float(data.get('NR', 0)),
        'TR':                  float(data.get('TR', 0)),
        'VR':                  float(data.get('VR', 0)),
        'SUR1':                float(data.get('SUR1', 0)),
        'SUR2':                float(data.get('SUR2', 0)),
        'SUR3':                float(data.get('SUR3', 0)),
        'UR':                  float(data.get('UR', 0)),
        'FR':                  float(data.get('FR', 0)),
        'OR':                  float(data.get('OR', 0)),
        'RR':                  float(data.get('RR', 0)),
        'BR':                  float(data.get('BR', 0)),
        'MR':                  float(data.get('MR', 0)),
        'CR':                  float(data.get('CR', 1)),
        'Green frogs':         float(data.get('Green frogs', 0)),
        'Brown frogs':         float(data.get('Brown frogs', 0)),
        'Common toad':         float(data.get('Common toad', 0)),
        'Fire-bellied toad':   float(data.get('Fire-bellied toad', 0)),
        'Common newt':         float(data.get('Common newt', 0)),
        'Great crested newt':  float(data.get('Great crested newt', 0)),
        'Motorway_A1':         1.0 if motorway == 'A1'  else 0.0,
        'Motorway_S52':        1.0 if motorway == 'S52' else 0.0,
    }
    return np.array([row[col] for col in FEATURE_COLS], dtype=float).reshape(1, -1)


def build_result(model, X_sc):
    pred   = int(model.predict(X_sc)[0])
    proba  = model.predict_proba(X_sc)[0].tolist()
    classes = model.classes_.tolist()
    return {
        "prediction":    pred,
        "label":         "Presente" if pred == 1 else "Ausente",
        "probabilities": {str(c): round(p, 4) for c, p in zip(classes, proba)},
        "confidence":    round(max(proba) * 100, 2)
    }


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def health():
    return jsonify({
        "status":  "ok",
        "message": "Amphibian ML API — Render",
        "target":  "Tree frog (0=Ausente, 1=Presente)"
    })


@app.route("/predict/nn", methods=["POST"])
def predict_nn():
    data   = request.get_json(force=True)
    X_sc   = scaler.transform(encode(data))
    result = build_result(mlp_model, X_sc)
    result["model"] = "Red Neuronal (MLP)"
    return jsonify(result)


@app.route("/predict/lr", methods=["POST"])
def predict_lr():
    data   = request.get_json(force=True)
    X_sc   = scaler.transform(encode(data))
    result = build_result(logistic_model, X_sc)
    result["model"] = "Regresión Logística"
    return jsonify(result)


@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    data      = request.get_json(force=True)
    model_key = data.get("model", "nn")
    rows      = data.get("rows", [])
    if not rows:
        return jsonify({"error": "No se enviaron filas"}), 400

    model      = mlp_model if model_key == "nn" else logistic_model
    model_name = "Red Neuronal (MLP)" if model_key == "nn" else "Regresión Logística"

    X_sc   = scaler.transform(np.vstack([encode(r) for r in rows]))
    preds  = model.predict(X_sc).tolist()
    probas = model.predict_proba(X_sc).tolist()
    classes = model.classes_.tolist()

    results = [{
        "prediction":    int(p),
        "label":         "Presente" if p == 1 else "Ausente",
        "confidence":    round(max(pb) * 100, 2),
        "probabilities": {str(c): round(v, 4) for c, v in zip(classes, pb)}
    } for p, pb in zip(preds, probas)]

    return jsonify({"model": model_name, "total": len(results), "predictions": results})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
