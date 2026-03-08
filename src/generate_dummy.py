import os
from PIL import Image
import random
import numpy as np

CLASS_NAMES = ['Early_Blight', 'Late_Blight', 'Healthy']

def generate_dummy_data(base_path='dataset', num_images=5):
    for class_name in CLASS_NAMES:
        class_dir = os.path.join(base_path, class_name)
        if not os.path.exists(class_dir):
            os.makedirs(class_dir)
        
        for i in range(num_images):
            # Generate random color image
            img_array = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
            img = Image.fromarray(img_array)
            img.save(os.path.join(class_dir, f"{class_name}_{i}.jpg"))
    print(f"Generated {num_images} dummy images for each class in {base_path}")

if __name__ == "__main__":
    generate_dummy_data()
