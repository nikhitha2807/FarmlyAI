import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models

def create_model(num_classes, input_shape=(224, 224, 3), freeze_base=True):
    """
    Creates a production-ready model based on MobileNetV2.
    """
    # 1. Base Model: MobileNetV2 pretrained on ImageNet
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )

    # 2. Freeze the base model
    if freeze_base:
        base_model.trainable = False

    # 3. Add custom head
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])

    return model

if __name__ == "__main__":
    # Test create_model
    m = create_model(num_classes=3)
    m.summary()
