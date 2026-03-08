FarmlyAI — AI Powered Precision Agriculture Platform

FarmlyAI is an AI-driven precision agriculture platform designed to detect plant diseases and forecast potential crop outbreaks using deep learning and environmental analysis. The platform leverages computer vision models and explainable AI techniques to provide accurate disease predictions and visual insights that support better agricultural decision-making.

The system integrates deep learning models, environmental risk modeling, and an interactive dashboard to deliver an accessible solution for early disease detection and crop health monitoring.

Key Features

Plant disease detection using deep learning models trained on plant leaf images

Transfer learning using MobileNetV2 for efficient and accurate predictions

Explainable AI using Grad-CAM to visualize model decision regions

Interactive dashboard for image upload and prediction visualization

Environmental risk analysis for potential disease outbreak forecasting

Technology Stack

Programming Language
Python

Deep Learning Frameworks
TensorFlow, Keras

Models
Convolutional Neural Networks (CNN), MobileNetV2

Explainability
Grad-CAM

Visualization and Interface
Streamlit

Domain
Computer Vision, Precision Agriculture

Project Structure
FarmlyAI
│
├── dataset/                Plant disease dataset
├── models/                 Trained deep learning models
├── training/               Model training scripts
├── app/                    Streamlit application
│   └── app.py
├── utils/                  Helper functions
├── requirements.txt        Project dependencies
└── README.md
Installation and Setup

Clone the repository:

git clone https://github.com/nikhithaathem/FarmlyAI.git

Navigate to the project directory:

cd FarmlyAI

Install dependencies:

pip install -r requirements.txt

Run the application:

streamlit run app.py
System Workflow

The user uploads a plant leaf image through the dashboard.

The deep learning model processes the image.

The system predicts the plant disease category.

Grad-CAM generates a heatmap to highlight affected regions.

The dashboard displays prediction results and insights.

Future Enhancements

Support for additional crop diseases

Integration with environmental sensor data

Real-time disease risk prediction

Mobile application support

Cloud deployment for scalable access

Author

Athem Nikhitha
B.Tech Computer Science and Engineering
KL University, Hyderabad

Email: nikhithaathem@gmail.com

GitHub: github.com/nikhithaathem
LinkedIn: https://www.linkedin.com/in/nikhitha-athem-bb982a29b/
