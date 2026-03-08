# Potato Leaf Disease Detection

This project implements a deep learning model to detect diseases in potato leaves using TensorFlow.

## Structure
- `src/`: Source code for data loading, model definition, training, and evaluation.
- `notebooks/`: Jupyter notebooks for data exploration and experimentation.
- `dataset/`: Directory to store the dataset.

## Setup
1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`.
3. Download the dataset and place it in `dataset/`.
4. Run training: `python src/train.py`.

## Contents
- **src/data_loader.py**: Handles data loading and preprocessing.
- **src/model.py**: Defines the CNN architecture.
- **src/train.py**: Training loop and model saving.
- **src/evaluate.py**: Evaluation metrics and model evaluation.
- **src/predict.py**: Inference script.
- **src/app.py**: Simple web interface for inference.
