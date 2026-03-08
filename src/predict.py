import tensorflow as tf
import numpy as np
import os
import json
import logging
from PIL import Image
from src.explainability import generate_gradcam

# Configure Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SmartPotatoPredictor:
    """
    Production-grade predictor for Potato Disease Detection.
    Integrates Deep Learning, Grad-CAM Explainability, and Environmental Risk Analysis.
    """
    
    def __init__(self, model_dir='models'):
        self.model_dir = model_dir
        self.model_path = os.path.join(model_dir, 'best_model.h5')
        self.config_path = os.path.join(model_dir, 'class_indices.json')
        
        self.model = None
        self.class_mapping = None
        
        self._load_resources()
        logger.info("SmartPotatoPredictor initialized successfully.")

    def _load_resources(self):
        """Loads model and class indices once."""
        try:
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"Model not found at {self.model_path}")
            
            # Load the trained model
            self.model = tf.keras.models.load_model(self.model_path)
            logger.info(f"Model loaded from {self.model_path}")

            # Load class indices
            if os.path.exists(self.config_path):
                with open(self.config_path, 'r') as f:
                    # Invert the mapping: {"0": "Healthy"} -> {0: "Healthy"}
                    raw_indices = json.load(f)
                    self.class_mapping = {int(v): k for k, v in raw_indices.items()}
            else:
                # Default fallback for potato dataset
                self.class_mapping = {0: "Potato___Early_blight", 1: "Potato___Late_blight", 2: "Potato___healthy"}
                logger.warning("class_indices.json not found. Using default mapping.")
            
            logger.info(f"Class mapping: {self.class_mapping}")
            
        except Exception as e:
            logger.error(f"Failed to load resources: {str(e)}")
            raise

    def _preprocess_image(self, image_path):
        """Validates and preprocesses the image for the model."""
        try:
            img = Image.open(image_path).convert('RGB')
            img = img.resize((224, 224))
            img_array = tf.keras.preprocessing.image.img_to_array(img)
            img_array = img_array / 255.0  # Rescale to [0,1]
            img_array = np.expand_dims(img_array, axis=0)
            return img_array
        except Exception as e:
            logger.error(f"Image preprocessing failed for {image_path}: {e}")
            raise

    def _predict_environmental_risk(self, temperature, humidity, rainfall):
        """
        Calculates a rule-based environmental risk probability for Blight.
        High Risk: Temp (10-25C), Humidity (>80%), High Rainfall.
        """
        risk_score = 0.0
        
        # Temperature factor (Optimal for blight: 10-25C)
        if 10 <= temperature <= 25:
            risk_score += 0.3
        elif 5 <= temperature < 10 or 25 < temperature <= 30:
            risk_score += 0.1
            
        # Humidity factor (Crucial: >80%)
        if humidity > 80:
            risk_score += 0.5
        elif humidity > 60:
            risk_score += 0.2
            
        # Rainfall factor
        if rainfall > 10: # mm/day
            risk_score += 0.2
        elif rainfall > 2:
            risk_score += 0.1
            
        probability = min(risk_score, 1.0)
        
        if probability > 0.7:
            label = "High Risk"
        elif probability > 0.4:
            label = "Moderate Risk"
        else:
            label = "Low Risk"
            
        return probability, label

    def predict(self, image_path, temperature=20, humidity=70, rainfall=0):
        """
        Executes the full prediction pipeline.
        """
        try:
            # 1. Image Processing
            img_array = self._preprocess_image(image_path)
            
            # 2. Disease Prediction
            preds = self.model.predict(img_array, verbose=0)
            class_idx = np.argmax(preds[0])
            confidence = float(np.max(preds[0]))
            
            # 3. Clean Class Name
            raw_class_name = self.class_mapping.get(class_idx, "Unknown")
            clean_name = raw_class_name.replace("Potato___", "").replace("_", " ").title()
            
            # 4. Explainability (Grad-CAM)
            cam_result = generate_gradcam(self.model, img_array)
            heatmap_path = cam_result.get("overlay_path")
            
            # 5. Environmental Risk
            risk_prob, risk_label = self._predict_environmental_risk(temperature, humidity, rainfall)
            
            return {
                "disease": clean_name,
                "confidence": round(confidence * 100, 2),
                "heatmap_path": heatmap_path,
                "risk_probability": round(risk_prob * 100, 2),
                "risk_label": risk_label
            }

        except Exception as e:
            logger.error(f"Prediction pipeline failed: {str(e)}")
            return {
                "error": str(e),
                "disease": "Error",
                "confidence": 0.0
            }

if __name__ == "__main__":
    # Test script
    predictor = SmartPotatoPredictor()
    # Replace with a real path if available for manual testing
    # result = predictor.predict('dataset/Potato___healthy/image.jpg')
    # print(result)
