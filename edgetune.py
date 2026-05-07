import time
import numpy as np
import onnxruntime as ort
import requests


session = ort.InferenceSession("cnn_model.onnx")
input_name = session.get_inputs()[0].name

EDGE_URL = "http://127.0.0.1:5000/predict"


def run_on_device(input_data):
    start = time.time()
    session.run(None, {input_name: input_data})
    end = time.time()
    return end - start


def run_on_edge(input_data):
    start = time.time()
    requests.post(EDGE_URL, json={"input": input_data.tolist()})
    end = time.time()
    return end - start


def decide_and_run():
    input_data = np.random.randn(1, 3, 32, 32).astype(np.float32)

    device_time = run_on_device(input_data)
    edge_time = run_on_edge(input_data)

    print(f"Device Time: {device_time:.4f} sec")
    print(f"Edge Time: {edge_time:.4f} sec")

    if device_time < edge_time:
        decision = "DEVICE"
        final_time = device_time
    else:
        decision = "EDGE"
        final_time = edge_time

    print(f"\nDecision: RUN ON {decision}")
    print(f"Final Latency: {final_time:.4f} sec")


if __name__ == "__main__":
    decide_and_run()