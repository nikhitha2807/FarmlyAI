import tensorflow as tf
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd

def evaluate(model_path, dataset_path):
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        return

    model = tf.keras.models.load_model(model_path)
    
    # Load dataset using ImageDataGenerator to perform rescaling
    datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
    
    generator = datagen.flow_from_directory(
        dataset_path,
        target_size=(224, 224),
        batch_size=32,
        class_mode='sparse',
        shuffle=False
    )
    
    class_names = list(generator.class_indices.keys())
    
    y_true = generator.classes
    y_pred = []
    
    # Predict in batches
    predictions = model.predict(generator)
    y_pred = np.argmax(predictions, axis=1)
    
    print("\nClassification Report:\n")
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    cm = confusion_matrix(y_true, y_pred)
    print("\nConfusion Matrix:\n")
    print(cm)
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.show()

if __name__ == "__main__":
    # Example usage: python src/evaluate.py --model_path models/1 --dataset_path dataset/Test
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate a trained model.")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the saved model directory")
    parser.add_argument("--dataset_path", type=str, default="dataset/Test", help="Path to the test dataset")
    
    args = parser.parse_args()
    evaluate(args.model_path, args.dataset_path)
