import onnxruntime as ort
import numpy as np
import time

session = ort.InferenceSession("cnn_model.onnx")
input_name = session.get_inputs()[0].name

num_runs = 1000  # simulate dataset

start = time.time()

for _ in range(num_runs):
    input_data = np.random.randn(1, 3, 32, 32).astype(np.float32)
    outputs = session.run(None, {input_name: input_data})

end = time.time()

print("ONNX Total Inference Time:", end - start, "seconds")