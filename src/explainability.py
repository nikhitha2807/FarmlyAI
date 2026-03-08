import tensorflow as tf
import numpy as np
import cv2
import os
import logging
import matplotlib.cm as cm
from datetime import datetime

# Configure Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def find_last_conv_layer(model):
    """
    Safely detects the last convolutional layer with a 4D output shape.
    Iterates through top-level and nested layers (Functional bases).
    """
    logger.info("Searching for last convolutional layer...")
    
    # 1. Search in top-level layers
    for layer in reversed(model.layers):
        if len(layer.output_shape) == 4:
            logger.info(f"Detected last conv layer at top-level: {layer.name}")
            return model, layer.name
            
    # 2. Search in nested base models (e.g., MobileNetV2 Functional object)
    if hasattr(model, 'layers') and len(model.layers) > 0:
        base_model = model.layers[0]
        if hasattr(base_model, 'layers'):
            for layer in reversed(base_model.layers):
                if len(layer.output_shape) == 4:
                    logger.info(f"Detected last conv layer in nested base: {layer.name}")
                    return base_model, layer.name

    logger.error("No convolutional layer with 4D output found in the model.")
    raise ValueError("Target convolutional layer not found. Grad-CAM requires a spatial layer.")

def generate_gradcam(model, img_array, intensity=0.4):
    """
    Generates Grad-CAM heatmap and blends it with the original image.
    
    Args:
        model: The trained Keras model.
        img_array: Preprocessed image tensor (1, 224, 224, 3) normalized to [0,1].
        intensity: Blending weight for the heatmap overlay.
        
    Returns:
        dict: Containing 'heatmap_array' and 'overlay_path'.
    """
    try:
        # Detect the target layer safely
        target_model, last_conv_layer_name = find_last_conv_layer(model)
        
        # Build the gradient model
        # Supports nested Functional model within a Sequential wrapper
        if target_model != model:
            grad_model = tf.keras.models.Model(
                inputs=[model.inputs],
                outputs=[target_model.get_layer(last_conv_layer_name).output, model.output]
            )
        else:
            grad_model = tf.keras.models.Model(
                inputs=[model.inputs],
                outputs=[model.get_layer(last_conv_layer_name).output, model.output]
            )

        # Record operations for gradient calculation
        with tf.GradientTape() as tape:
            last_conv_layer_output, preds = grad_model(img_array)
            class_idx = np.argmax(preds[0])
            loss = preds[:, class_idx]

        # Compute gradients and global average pool them
        grads = tape.gradient(loss, last_conv_layer_output)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        # Weight the feature map by pooled gradients
        last_conv_layer_output = last_conv_layer_output[0]
        heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)

        # Normalize the heatmap to [0, 1]
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
        heatmap = heatmap.numpy()

        # Prepare original image for overlay (Convert to 0-255 uint8)
        img = img_array[0]
        if np.max(img) <= 1.0:
            img = (img * 255).astype(np.uint8)
        
        # Determine output dimensions (matches original input size)
        height, width = img.shape[:2]

        # Resize heatmap and apply JET colormap
        heatmap_resized = cv2.resize(heatmap, (width, height))
        heatmap_rescaled = np.uint8(255 * heatmap_resized)
        
        jet_heatmap = cv2.applyColorMap(heatmap_rescaled, cv2.COLORMAP_JET)
        
        # Blend original image with heatmap (RGB to BGR conversion for OpenCV)
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        overlay_bgr = cv2.addWeighted(img_bgr, 1.0, jet_heatmap, intensity, 0)

        # Save the result with a timestamp
        output_dir = os.path.join(os.getcwd(), 'models', 'outputs')
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"gradcam_{timestamp}.png"
        overlay_path = os.path.join(output_dir, filename)
        
        cv2.imwrite(overlay_path, overlay_bgr)
        logger.info(f"Production Grad-CAM saved: {overlay_path}")

        return {
            "heatmap_array": heatmap,
            "overlay_path": overlay_path
        }

    except Exception as e:
        logger.error(f"Grad-CAM generation failed: {str(e)}", exc_info=True)
        return {
            "heatmap_array": None,
            "overlay_path": None
        }

if __name__ == "__main__":
    logger.info("Explainability module initialized for production use.")
