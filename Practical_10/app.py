
import torch
import torchvision as tv
from flask import Flask, request, jsonify
from PIL import Image

# 1. Load trained model
model = torch.jit.load("model.pt")
model.eval()

# 2. Flask setup
app = Flask(__name__)

classes = ["cat", "dog"]

transform = tv.models.ResNet18_Weights.DEFAULT.transforms()

# 3. Home endpoint
@app.route("/")
def home():
    return "Model API is running!"

# 4. Prediction endpoint
@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    try:
        img = Image.open(request.files["file"]).convert("RGB")
    except (OSError, ValueError):
        return jsonify({"error": "Invalid image"}), 400

    X = transform(img).unsqueeze(0)

    with torch.no_grad():
        output = model(X)
        index = output.argmax(1).item()

    return jsonify({
        "class_id": index,
        "label": classes[index]
    })

# 5. Start server
if __name__ == "__main__":
    app.run(port=5000)
