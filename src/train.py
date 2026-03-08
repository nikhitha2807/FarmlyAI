import tensorflow as tf
from src.data_loader import get_data_generators
from src.model import create_model
import os
import argparse
import json
import pandas as pd
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

# Constants
BATCH_SIZE = 32
IMAGE_SIZE = 224
CHANNELS = 3

def main(data_dir, epochs=50):
    # 1. Setup Directories
    models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    os.makedirs(models_dir, exist_ok=True)

    # 2. Get Data Generators
    train_generator, val_generator, class_indices = get_data_generators(
        data_dir, 
        batch_size=BATCH_SIZE, 
        target_size=(IMAGE_SIZE, IMAGE_SIZE)
    )
    
    # Save class_indices.json
    with open(os.path.join(models_dir, 'class_indices.json'), 'w') as f:
        json.dump(class_indices, f, indent=4)
    print(f"Class indices saved to {os.path.join(models_dir, 'class_indices.json')}")

    num_classes = len(class_indices)
    print(f"Training on {num_classes} classes.")

    # 3. Create and Compile Model
    model = create_model(num_classes=num_classes)
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()

    # 4. Callbacks
    checkpoint_path = os.path.join(models_dir, 'best_model.h5')
    checkpoint = ModelCheckpoint(
        checkpoint_path,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )

    # 5. Training
    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=val_generator,
        callbacks=[checkpoint, early_stopping, reduce_lr]
    )

    # 6. Save History
    history_df = pd.DataFrame(history.history)
    history_file = os.path.join(models_dir, "history.csv")
    history_df.to_csv(history_file, index=False)
    print(f"Training history saved to {history_file}")
    print(f"Best model saved to {checkpoint_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train the potato disease model using MobileNetV2.")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs to train")
    args = parser.parse_args()
    
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'dataset')
    
    if not os.path.exists(data_dir):
        print(f"Dataset directory not found at {data_dir}.")
    else:
        main(data_dir, epochs=args.epochs)
