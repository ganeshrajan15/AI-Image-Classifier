import torch
import requests
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights
import gradio as gr

# Load pretrained model
weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights)
model.eval()

# Download ImageNet labels
response = requests.get(
    "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
)

labels = response.text.splitlines()

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# Prediction function
def predict(inp):
    inp = transform(inp).unsqueeze(0)

    with torch.no_grad():
        prediction = torch.nn.functional.softmax(
            model(inp)[0],
            dim=0
        )

    confidences = {
        labels[i]: float(prediction[i])
        for i in range(len(labels))
    }

    return confidences

# Gradio app
gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=3),
    title="AI Image Classifier",
    description="Upload an image and let AI predict the object."
).launch()