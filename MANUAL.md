# Manual

This guide explains how to run the Guitar vs Sitar classifier project and how to use the saved model.

## 1. Environment setup

Create a Python environment and install the dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision numpy matplotlib scikit-learn seaborn tqdm opencv-python pillow
```

If you prefer to run the notebook in Google Colab, upload the notebook and install packages in a code cell before running the training cells.

## 2. Prepare the dataset

The notebook expects the dataset to be available under:

- `gvs_dataset/Train_Imgs`
- `gvs_dataset/Test_Imgs`

If the folders are missing, run the notebook's dataset download cell (it uses `gdown`) or place the dataset into the expected directories.

## 3. Run the notebook

Open the notebook file:

```bash
jupyter notebook Notebook/Gitaar_Vs_Sitaar.ipynb
```

Then run the cells in order:

1. Import libraries and configure training settings
2. Download or prepare the dataset
3. Create the training and test loaders
4. Build the transfer-learning model
5. Train the model
6. Evaluate accuracy, precision, and recall
7. Save the final model to `Models/guitar_vs_sitar_best.pth`

## 4. Use the saved model

The saved checkpoint is `Models/guitar_vs_sitar_best.pth`.

A minimal loading example is shown below:

```python
import torch
import torch.nn as nn
from torchvision import models
from PIL import Image
import torchvision.transforms as transforms

classes = ['Guitar', 'Sitar']

model = models.mobilenet_v3_large(pretrained=False)
model.classifier[3] = nn.Linear(model.classifier[3].in_features, 2)
model.load_state_dict(torch.load('Models/guitar_vs_sitar_best.pth', map_location='cpu'))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

image = Image.open('your-image.jpg').convert('RGB')
input_tensor = transform(image).unsqueeze(0)
with torch.no_grad():
    output = model(input_tensor)
    pred = output.argmax(dim=1).item()
    print(classes[pred])
```

## 5. Expected output

The notebook prints:

- training loss per epoch
- test accuracy
- macro precision
- macro recall
- confusion matrix

## 6. Troubleshooting

- If the notebook cannot find the dataset, verify that the `gvs_dataset` folder exists at the project root.
- If `torchvision` or `torch` installation fails, upgrade `pip` and reinstall the packages.
- If GPU is available, the notebook will automatically use it.
