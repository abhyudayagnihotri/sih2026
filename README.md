# 🌿 Medicinal Plant & Raw Material Identification System

An image-based machine learning system for identifying medicinal plants and raw medicinal materials using Computer Vision and Deep Learning (PyTorch, Transfer Learning with EfficientNet-B0), served via a FastAPI backend and interactive web interface.

---

## 📌 System Overview

The system automates the identification of medicinal plants and raw materials from digital images. Input images undergo preprocessing, feature extraction through a fine-tuned deep neural network, and probability mapping to predict the plant species along with confidence scores and detailed botanical / traditional medicinal information.

```
Input Image ──► Image Preprocessing ──► Deep Learning Model (EfficientNet-B0) ──► Classification
                                                                                         │
                                                                 ┌───────────────────────┴───────────────────────┐
                                                                 ▼                                               ▼
                                                       Predicted Plant & Class Probabilities            Botanical Metadata
                                                       (e.g., Tulsi - 94.2%)                         (Scientific Name, Uses)
```

---

## ✨ Features

- 📷 **Image Upload & Camera Support**: Drag-and-drop file upload, browse picker, and live webcam photo capture.
- 🤖 **Deep Learning Model**: PyTorch transfer learning with EfficientNet-B0 (and ResNet / custom CNN fallbacks).
- 🌿 **12 Target Medicinal Classes**: Tulsi, Neem, Aloe Vera, Ashwagandha, Mint, Brahmi, Giloy, Moringa, Amla, Curry Leaf, Turmeric, Ginger.
- 📊 **Confidence & Candidate Visualizer**: Interactive top-3 probability breakdown with dynamic progress bars.
- 🔬 **Botanical & Ayurvedic Metadata**: Common & scientific names, family, category, active chemical compounds, traditional uses (Ayurveda/Siddha/Unani), visual markers, and safety warnings.
- ⚡ **FastAPI Backend**: High-performance RESTful API endpoints for server-side prediction and static frontend delivery.
- 🌐 **Modern Web Frontend**: Emerald botanical dark-theme UI built with responsive HTML5, CSS3, and Vanilla JavaScript.
- 📓 **Jupyter Notebooks**: Complete EDA (`data_analysis.ipynb`) and PyTorch fine-tuning notebook (`model_training.ipynb`).

---

## 🏗️ Technology Stack

| Component | Technology |
| :--- | :--- |
| **Language** | Python 3.9+ |
| **Deep Learning** | PyTorch, Torchvision |
| **Model Architecture** | EfficientNet-B0 (Transfer Learning) / ResNet18 |
| **Image Processing** | OpenCV, Pillow (PIL), NumPy |
| **Data Processing** | Pandas, Scikit-learn |
| **Backend API** | FastAPI, Uvicorn, Pydantic |
| **Frontend UI** | HTML5, Vanilla CSS3, JavaScript (ES6+) |
| **Database / Storage** | JSON (`plant_data.json`) |

---

## 📁 Project Directory Structure

```
medicinal-plant-identification/
├── dataset/
│   ├── train/                 # 12 class subdirectories for model training
│   ├── validation/            # Validation images split
│   └── test/                  # Test set images for evaluation & web samples
├── scripts/
│   └── generate_sample_dataset.py # Automated synthetic benchmark dataset generator
├── notebooks/
│   ├── data_analysis.ipynb    # Class distributions, image shapes & RGB histograms
│   └── model_training.ipynb   # Interactive transfer learning notebook
├── ml/
│   ├── __init__.py
│   ├── model.py               # PyTorch EfficientNet-B0 model architecture
│   ├── preprocessing.py       # Data augmentations & image transformations
│   ├── train.py               # Model training loop & checkpoint saver
│   ├── evaluate.py            # Test evaluation metrics & confusion matrix
│   └── predict.py             # Inference pipeline & CLI
├── models/
│   ├── class_names.json       # Exported class list
│   └── medicinal_plant_model.pth # Trained model weights checkpoint
├── backend/
│   ├── __init__.py
│   ├── main.py                # FastAPI app & static server
│   ├── schemas.py             # Pydantic data schemas
│   └── plant_data.json        # Rich botanical & traditional uses database
├── frontend/
│   ├── index.html             # Main web interface
│   ├── style.css              # Botanical dark aesthetic styling
│   └── script.js              # Dropzone, webcam, and API integration
├── tests/
│   └── test_backend.py        # PyTest suit for API endpoints
├── requirements.txt           # Dependency requirements
├── .gitignore
└── README.md
```

---

## 🚀 Quick Start & Installation

### 1. Clone Repository & Navigate
```bash
cd D:\Academia\Projects\SIH\medicinal-plant-identification
```

### 2. Set Up Virtual Environment (Recommended)
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🔄 Dataset Generation & Model Pipeline

### Step 1: Generate Benchmark Dataset
```bash
python scripts/generate_sample_dataset.py
```

### Step 2: Train Deep Learning Model
```bash
python ml/train.py --epochs 12 --batch_size 16 --lr 0.001 --backbone efficientnet_b0
```
*The best weights checkpoint will be saved to `models/medicinal_plant_model.pth`.*

### Step 3: Evaluate Model Performance
```bash
python ml/evaluate.py
```
*Calculates Accuracy, Precision, Recall, F1 Score, and prints the confusion matrix.*

### Step 4: Run CLI Inference on an Image
```bash
python ml/predict.py --image dataset/test/tulsi/tulsi_0.png
```

---

## 🌐 Running the FastAPI Web Application

Start the local development server:
```bash
uvicorn backend.main:app --reload --port 8000
```

Open your browser and navigate to:
👉 **`http://localhost:8000`**

### API Endpoints Summary

- `POST /api/predict` - Accepts image multipart upload; returns prediction & plant metadata.
- `GET /api/plants` - Returns complete botanical database for all supported plants.
- `GET /api/plants/{class_name}` - Returns detailed metadata for a specific plant.
- `GET /api/health` - System health check & loaded model information.

---

## ⚠️ Medical Disclaimer

This project is intended strictly for educational, research, and technical demonstration purposes. Predictions generated by this system are based on visual computer vision models and must **not** be treated as professional botanical or medical diagnosis. Always consult a qualified healthcare practitioner or botanist before using any plant material for medicinal applications.
