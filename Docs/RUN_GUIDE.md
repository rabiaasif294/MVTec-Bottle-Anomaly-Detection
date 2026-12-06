# MVTec Bottle Anomaly Detection — Run Guide

This guide explains how to run the project locally and using Docker.

## 1. Requirements

- Python 3.12
- Git
- Docker Desktop (for Docker execution)

## 2. Run Locally (Windows CMD)

Open CMD in the project directory.

### Step 1: Create a virtual environment

```cmd
python -m venv .venv
```

### Step 2: Activate the environment

```cmd
.venv\Scripts\activate
```

### Step 3: Install dependencies

```cmd
pip install -r requirements.txt
```

### Step 4: Start the Streamlit application

```cmd
python -m streamlit run app.py
```

Open the application in your browser:

http://localhost:8501

## 3. Run Using Docker

Make sure Docker Desktop is running.

### Step 1: Build the Docker image

Run this command from the project root:

```cmd
docker build -t mvtec-bottle-anomaly .
```

### Step 2: Create and start the container

```cmd
docker run -d --name mvtec-bottle-app -p 8501:8501 mvtec-bottle-anomaly
```

### Step 3: Open the application

http://localhost:8501

### Step 4: Stop the container

```cmd
docker stop mvtec-bottle-app
```

To remove the stopped container:

```cmd
docker rm mvtec-bottle-app
```

## 4. Project Notes

- Upload a bottle image in JPG, JPEG, or PNG format.
- The application compares predictions from CNN Autoencoder and ResNet18.
- Both models display anomaly scores and anomaly maps.
- The trained model weights are stored in the `models/` directory.
- Model thresholds and application settings are maintained in the root `config.py` file.
- The original training and experimentation notebook is located in `notebooks/`.

