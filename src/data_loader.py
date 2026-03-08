import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os
import json

# Constants
IMAGE_SIZE = 224
BATCH_SIZE = 32

def get_data_generators(data_dir, batch_size=BATCH_SIZE, target_size=(IMAGE_SIZE, IMAGE_SIZE)):
    """
    Creates and returns training and validation data generators.
    Ensures data augmentation is ONLY applied to the training set.
    """
    
    validation_split = 0.2
    seed = 42
    
    # 1. Training Generator with Data Augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=validation_split
    )

    # 2. Validation Generator with ONLY Rescaling
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=validation_split
    )

    # 3. Training Flow
    train_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='training',
        shuffle=True,
        seed=seed
    )

    # 4. Validation Flow
    val_generator = val_datagen.flow_from_directory(
        data_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation',
        shuffle=False,
        seed=seed
    )
    
    class_indices = train_generator.class_indices
    
    print("\n" + "="*30)
    print("CLASS MAPPING:")
    for class_name, index in class_indices.items():
        print(f"  {index} : {class_name}")
    print("="*30 + "\n")
    
    return train_generator, val_generator, class_indices

if __name__ == '__main__':
    base_dir = os.path.join(os.path.dirname(__file__), '..', 'dataset')
    if os.path.exists(base_dir):
        try:
            train_gen, val_gen, classes = get_data_generators(base_dir)
            print(f"Total training samples: {train_gen.samples}")
            print(f"Total validation samples: {val_gen.samples}")
        except Exception as e:
            print(f"Error: {e}")
    else:
        print(f"Directory {base_dir} not found.")
