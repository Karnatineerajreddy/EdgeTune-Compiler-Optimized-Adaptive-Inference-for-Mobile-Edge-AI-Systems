import torch
from train_model import CNN  # reuse your model class

# Load model
model = CNN()
model.load_state_dict(torch.load("cnn_model.pth"))
model.eval()

# Dummy input
dummy_input = torch.randn(1, 3, 32, 32)

# Export to ONNX
torch.onnx.export(model, dummy_input, "model.onnx", opset_version=18)

print("Model exported to ONNX successfully!")