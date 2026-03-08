# 📸 How to Add Plant Disease Images to FarmlyAI Encyclopedia

## Method 1: Using Local Images (Recommended for Production)

### Step 1: Create an Images Directory
```bash
mkdir -p src/assets/disease_images
```

### Step 2: Organize Your Images
Place your disease images in the folder with descriptive names:
```
src/assets/disease_images/
├── potato_early_blight.jpg
├── potato_late_blight.jpg
├── corn_rust.jpg
├── rice_blast.jpg
└── tomato_mosaic.jpg
```

### Step 3: Update the Code
In `src/app.py`, replace the Unsplash URLs with local paths:

```python
# OLD (Unsplash URLs):
potato_diseases = [
    ("Early Blight", "https://images.unsplash.com/photo-...", "Description", "Fungal"),
]

# NEW (Local images):
potato_diseases = [
    ("Early Blight", "src/assets/disease_images/potato_early_blight.jpg", "Description", "Fungal"),
]
```

---

## Method 2: Using Online Image URLs

### Free Image Sources:
1. **Unsplash** (https://unsplash.com) - Free high-quality photos
2. **Pexels** (https://pexels.com) - Free stock photos
3. **PlantVillage Dataset** (https://www.kaggle.com/datasets/emmarex/plantdisease) - Real disease images
4. **Google Images** - Search with usage rights filter

### How to Get Image URLs:
1. Find your disease image
2. Right-click → "Copy image address"
3. Paste the URL in your code

**Example:**
```python
("Early Blight", "https://example.com/early_blight.jpg", "Description", "Fungal")
```

---

## Method 3: Using Your Own Dataset

### If you have a trained model with images:

1. **Store images in your project:**
```
potato-disease-detection/
├── data/
│   └── disease_images/
│       ├── potatoes/
│       │   ├── early_blight_1.jpg
│       │   ├── early_blight_2.jpg
│       │   └── late_blight_1.jpg
│       ├── corn/
│       └── rice/
```

2. **Load images dynamically:**
```python
import os

def get_disease_images(crop_type):
    image_dir = f"data/disease_images/{crop_type}"
    images = []
    for file in os.listdir(image_dir):
        if file.endswith(('.jpg', '.png', '.jpeg')):
            images.append(os.path.join(image_dir, file))
    return images
```

---

## Method 4: Using Base64 Encoding (For Small Images)

### Convert image to Base64:
```python
import base64

def image_to_base64(image_path):
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode()

# Usage in HTML:
img_data = image_to_base64("path/to/image.jpg")
html = f'<img src="data:image/jpeg;base64,{img_data}">'
```

---

## 🎨 Best Practices for Disease Images

### Image Requirements:
- **Format:** JPG, PNG, or WEBP
- **Size:** 500-1000px width (for web)
- **Aspect Ratio:** 4:3 or 16:9
- **File Size:** < 500KB (compress if needed)
- **Quality:** Clear, well-lit, focused on disease symptoms

### Image Optimization Tools:
- **TinyPNG** (https://tinypng.com) - Compress images
- **Squoosh** (https://squoosh.app) - Google's image optimizer
- **ImageMagick** - Command-line tool

```bash
# Resize and compress with ImageMagick:
convert input.jpg -resize 800x600 -quality 85 output.jpg
```

---

## 📝 Example: Complete Disease Entry

```python
potato_diseases = [
    (
        "Early Blight",                                    # Disease Name
        "src/assets/disease_images/potato_early_blight.jpg",  # Image Path
        "Concentric dark rings on older leaves with yellowing around lesions. Caused by Alternaria solani.",  # Description
        "Fungal"                                           # Type
    ),
    (
        "Late Blight",
        "src/assets/disease_images/potato_late_blight.jpg",
        "Water-soaked lesions that rapidly turn brown and black. Affects leaves, stems, and tubers.",
        "Fungal"
    ),
]
```

---

## 🔄 Dynamic Image Loading (Advanced)

### Load from a CSV file:
```python
import pandas as pd

# diseases.csv:
# name,image_path,description,type
# Early Blight,images/potato_early_blight.jpg,Concentric rings,Fungal

df = pd.read_csv("diseases.csv")
potato_diseases = df.to_dict('records')
```

---

## 🌐 Recommended Free Disease Image Datasets

1. **PlantVillage Dataset** (Kaggle)
   - 54,000+ images
   - 38 disease classes
   - https://www.kaggle.com/datasets/emmarex/plantdisease

2. **Plant Pathology 2020** (Kaggle)
   - Apple leaf diseases
   - https://www.kaggle.com/c/plant-pathology-2020-fgvc7

3. **Crop Disease Dataset** (GitHub)
   - Multiple crops
   - https://github.com/spMohanty/PlantVillage-Dataset

---

## 💡 Quick Start Example

### Replace Unsplash URLs with Real Disease Images:

1. Download PlantVillage dataset
2. Extract to `data/disease_images/`
3. Update code:

```python
# In app.py, find the disease definitions and replace URLs:

potato_diseases = [
    ("Early Blight", "data/disease_images/Potato___Early_blight/image1.jpg", "...", "Fungal"),
    ("Late Blight", "data/disease_images/Potato___Late_blight/image1.jpg", "...", "Fungal"),
]
```

---

## 🎯 Current Image Locations in Code

Search for these sections in `src/app.py`:

- **Line ~450:** `potato_diseases = [...]`
- **Line ~470:** `corn_diseases = [...]`
- **Line ~490:** `rice_diseases = [...]`
- **Line ~510:** `tomato_diseases = [...]`

Replace the second parameter (image URL) with your own image paths!

---

## ✅ Testing Your Images

After adding images, test by:
1. Restart Streamlit: `streamlit run src/app.py`
2. Navigate to the Encyclopedia section
3. Check if images load correctly
4. Verify image quality and alignment

---

**Need Help?** Check if:
- Image path is correct (relative to app.py)
- Image file exists
- File extension matches (.jpg, .png)
- Image is not corrupted
