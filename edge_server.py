from flask import Flask, request, jsonify
import onnxruntime as ort
import numpy as np

app = Flask(__name__)

session = ort.InferenceSession("cnn_model.onnx")
input_name = session.get_inputs()[0].name

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json["input"]
    input_data = np.array(data).astype(np.float32)

    output = session.run(None, {input_name: input_data})

    return jsonify({"status": "ok"})

if __name__ == "__main__":
    app.run(port=5000)