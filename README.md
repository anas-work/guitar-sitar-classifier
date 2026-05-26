# Guitar vs Sitar Classifier

This project trains a transfer-learning image classifier to distinguish between **Guitar** and **Sitar** images.

## Project overview

- The main notebook is in `Notebook/Gitaar_Vs_Sitaar.ipynb`
- The trained model weights are stored in `Models/guitar_vs_sitar_best.pth`
- The notebook uses a pretrained `MobileNetV3` model and fine-tunes it on a small image dataset
- The final output includes accuracy, precision, recall, and a confusion matrix

## What is included

- `Notebook/Gitaar_Vs_Sitaar.ipynb`: end-to-end training and evaluation notebook
- `Models/guitar_vs_sitar_best.pth`: saved model weights for the classifier
- `README.md`: project summary
- `MANUAL.md`: step-by-step usage guide

## Requirements

Install the following Python packages before running the notebook:

- `torch`
- `torchvision`
- `numpy`
- `matplotlib`
- `scikit-learn`
- `seaborn`
- `tqdm`
- `opencv-python`
- `Pillow`

## Notebook workflow

1. Open `Notebook/Gitaar_Vs_Sitaar.ipynb` in Jupyter Notebook or JupyterLab.
2. Run the setup cells to install dependencies and import libraries.
3. Download or prepare the dataset so that the notebook can access:
   - `gvs_dataset/Train_Imgs`
   - `gvs_dataset/Test_Imgs`
4. Train the model.
5. Evaluate the model on the test set.
6. Save the final model to `Models/guitar_vs_sitar_best.pth`.

## Model details

- Model: `mobilenet_v3_large`
- Transfer learning: classifier head replaced with a 2-class output layer
- Classes: `['Guitar', 'Sitar']`

## Notes

The dataset is not included in this repository. The notebook expects the dataset folders to be present locally or to be downloaded during execution.
