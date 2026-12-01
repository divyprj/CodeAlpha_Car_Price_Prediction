# Deployment Documentation

This document explains how to deploy the Used Car Price Prediction portal to common production hosting platforms.

---

## ☁️ Streamlit Community Cloud (Recommended)

Streamlit offers free hosting for open-source repositories directly connected to GitHub.

### Steps to Deploy:
1.  Push your code repository to GitHub (e.g. `https://github.com/divyprj/CodeAlpha_Car_Price_Prediction`).
2.  Log in to [Streamlit Share](https://share.streamlit.io/).
3.  Click **New App** and select your repository, branch (`master`), and the path to the entry file: `src/app.py`.
4.  Click **Deploy!** Streamlit will automatically install dependencies from `requirements.txt` and launch the app online.

---

## 🐳 Docker Deployment

You can containerize the application to deploy it on AWS, GCP, Azure, Render, or Railway.

### Create a `Dockerfile` in the root:
```dockerfile
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    software-properties-common \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Download the dataset
RUN python src/download_data.py

EXPOSE 8501

HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health

ENTRYPOINT ["streamlit", "run", "src/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

### Build and Run:
```bash
docker build -t car-price-predictor .
docker run -p 8501:8501 car-price-predictor
```
