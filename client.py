import requests
import numpy as np
import time

url = "http://127.0.0.1:5000/predict"

input_data = np.random.randn(1, 3, 32, 32).tolist()

num_requests = 100

start = time.time()

for _ in range(num_requests):
    response = requests.post(url, json={"input": input_data})

end = time.time()

print("Edge Inference Time:", end - start, "seconds")