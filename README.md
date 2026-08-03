# Face Mask Detection Using TensorFlow and OpenCV

## Overview

This project is a real-time Face Mask Detection system built using Python, TensorFlow, Keras, and OpenCV. The application detects human faces through a webcam feed and classifies them as **Mask** or **No Mask** using a Convolutional Neural Network (CNN).

The model is trained on a dataset containing images of people with and without face masks and can perform live predictions in real time.

---

## Features

* Real-time face detection using webcam
* Face Mask / No Mask classification
* Convolutional Neural Network (CNN) based model
* Automatic model training and saving
* Real-time prediction with confidence scores
* OpenCV-based face detection using Haar Cascade Classifier

---

## Tech Stack

### Programming Language

* Python

### Machine Learning & Deep Learning

* TensorFlow
* Keras
* Convolutional Neural Networks (CNN)

### Computer Vision

* OpenCV
* Haar Cascade Face Detection

### Data Processing

* NumPy

---

## Project Structure

```text
FaceMaskDetector/
│
├── facemask.py
├── train/
│   ├── with_mask/
│   └── without_mask/
│
├── test/
│   ├── with_mask/
│   └── without_mask/
│
├── mymodel.keras
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Model Architecture

The CNN model consists of:

* Input Layer (150 × 150 × 3)
* Conv2D + ReLU
* MaxPooling2D
* Conv2D + ReLU
* MaxPooling2D
* Conv2D + ReLU
* MaxPooling2D
* Flatten Layer
* Dense Layer (100 neurons)
* Output Layer (Sigmoid)

---

## Installation

### Clone Repository

```bash
git clone https://github.com/your-username/face-mask-detection.git
cd face-mask-detection
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Virtual Environment

#### Windows

```bash
venv\Scripts\activate
```

#### Linux / macOS

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Project

Start the application using:

```bash
python facemask.py
```

### First Run

* The model will be trained using the dataset.
* A file named `mymodel.keras` will be generated automatically.

### Future Runs

* The saved model will be loaded directly.
* Training will be skipped.
* Webcam detection will start immediately.

---

## Workflow

```text
Dataset
   ↓
CNN Training
   ↓
Model Saved (.keras)
   ↓
Webcam Input
   ↓
Face Detection
   ↓
Mask Classification
   ↓
Real-Time Output
```

---

## Results

* Achieved approximately 95% validation accuracy.
* Successfully performs real-time face mask detection through webcam input.
* Displays classification results directly on the video stream.

---

## Skills Demonstrated

* Machine Learning
* Deep Learning
* Computer Vision
* Convolutional Neural Networks (CNN)
* TensorFlow & Keras
* OpenCV
* Model Training & Evaluation
* Real-Time Image Processing

---

## Future Enhancements

* MobileNetV2 Transfer Learning
* Face Recognition Integration
* Multi-Person Detection
* Web Application Deployment using FastAPI
* Cloud Deployment on AWS

---

## Author

**Pavan Karuku**

Computer Science Engineer with interests in Artificial Intelligence, Machine Learning, Python Development, and Software Engineering.



