EdgeTune: Compiler-Optimized Adaptive Inference for Mobile Edge AI Systems

EdgeTune is an adaptive deep learning inference system designed to evaluate whether AI inference should run locally on a device or be offloaded to an edge server based on latency measurements.

The project explores the trade-off between:

Computation Cost (model execution time)
Communication Cost (network transmission delay)

By combining optimized inference using ONNX Runtime with a lightweight edge server built using Flask, the system dynamically selects the execution environment with lower overall latency.

Project Objective

Modern AI applications require real-time inference on resource-constrained devices such as smartphones and embedded systems. Although edge servers provide stronger computational capability, communication latency can reduce the overall performance advantage.

This project demonstrates that:

Performance is not only computation — it is computation + communication.

EdgeTune evaluates both local and edge-based execution and selects the optimal deployment strategy dynamically.

Features
Lightweight CNN model trained on CIFAR-10
ONNX model conversion for optimized deployment
ONNX Runtime inference acceleration
Flask-based edge server simulation
HTTP client-server communication
Adaptive latency-based decision system
Performance comparison between:
Baseline PyTorch inference
Optimized ONNX inference
Edge-based inference
System Architecture
Input Image
     │
     ▼
+-------------------+
|  Device Inference |
|  (ONNX Runtime)   |
+-------------------+
     │
     ├──────────────┐
     │              │
     ▼              ▼
Device Time     Edge Request
                    │
                    ▼
          +----------------+
          | Flask Edge     |
          | Server         |
          +----------------+
                    │
                    ▼
               Edge Time

        Compare Latencies
                    │
                    ▼
         Select Faster Option
Dataset

The project uses the CIFAR-10 dataset.

CIFAR-10 contains:

60,000 color images
10 object classes
32×32 image resolution

Classes include:

Airplane
Automobile
Bird
Cat
Deer
Dog
Frog
Horse
Ship
Truck
Technologies Used
Python
PyTorch
ONNX
ONNX Runtime
Flask
NumPy
Requests
Project Structure
EdgeTune/
│
├── train_model.py          # CNN model training
├── export_onnx.py          # ONNX conversion
├── onnx_inference.py       # Optimized ONNX inference
├── edge_server.py          # Flask edge server
├── client.py               # Client request to edge server
├── edgetune.py             # Adaptive decision system
├── model.onnx              # Exported ONNX model
├── README.md
Installation
1. Clone Repository
git clone YOUR_GITHUB_REPO_LINK
cd EdgeTune
2. Create Virtual Environment (Optional)
Windows
python -m venv venv
venv\Scripts\activate
Mac/Linux
python3 -m venv venv
source venv/bin/activate
3. Install Dependencies
pip install torch torchvision onnx onnxruntime flask requests numpy
Running the Project
Step 1 — Train the CNN Model
python train_model.py

This:

trains the CNN
measures baseline inference latency
Step 2 — Convert Model to ONNX
python export_onnx.py

This exports the trained PyTorch model into ONNX format.

Step 3 — Run Optimized ONNX Inference
python onnx_inference.py

This measures optimized inference latency using ONNX Runtime.

Step 4 — Start Edge Server
python edge_server.py

The Flask server will start on:

http://127.0.0.1:5000
Step 5 — Test Edge Inference

Open another terminal:

python client.py

This sends input data to the edge server and measures communication latency.

Step 6 — Run Full Adaptive System
python edgetune.py

Example Output:

Device Time: 0.0010 sec
Edge Time: 0.0557 sec

Decision: RUN ON DEVICE
Final Latency: 0.0010 sec
Experimental Results
Method	Latency
PyTorch (Baseline)	3.13 sec
ONNX (Optimized)	0.18 sec
Edge (Flask Server)	0.77 sec
Key Findings
ONNX Runtime significantly reduces inference latency
Edge execution is not always faster
Communication overhead impacts total performance
Adaptive decision-making improves efficiency
Core Insight
Total Latency = Computation Time + Communication Time

Even if edge servers compute faster, network communication can increase total inference time.

Limitations
Edge server is locally simulated using Flask
Real-world network conditions are not modeled
Lightweight CNN only
Simple latency-based decision strategy
Future Improvements
Real mobile device deployment
Dynamic network simulation
Energy-aware scheduling
Larger deep learning models
Reinforcement learning-based decision systems
References
ONNX Runtime
CIFAR-10 Dataset
PyTorch
Edge Computing Research Papers
Author

Neeraj Reddy Karnati
George Mason University

License

This project is intended for academic and educational purposes.
