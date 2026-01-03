# House Price Prediction System

A machine learning-powered web application that predicts California house prices using the California Housing Dataset from scikit-learn.

## 🚀 Features

- **Machine Learning Model**: Gradient Boosting Regressor trained on California Housing Dataset
- **FastAPI Backend**: RESTful API with automatic documentation
- **Modern Web Interface**: Responsive frontend with real-time predictions
- **Render Deployment Ready**: Pre-configured for easy cloud deployment

## 📁 Project Structure

```
House Price Prediction System/
├── main.py                 # FastAPI application
├── requirements.txt        # Python dependencies
├── render.yaml            # Render deployment config
├── README.md              # This file
├── model/
│   ├── train_model.py     # Model training script
│   ├── house_price_model.pkl  # Trained model (generated)
│   ├── scaler.pkl         # Feature scaler (generated)
│   └── feature_names.pkl  # Feature names (generated)
└── static/
    ├── index.html         # Frontend HTML
    ├── styles.css         # Styles
    └── script.js          # Frontend JavaScript
```

## 🛠️ Local Development

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python model/train_model.py
```

This will:

- Load the California Housing Dataset
- Train a Gradient Boosting model
- Save model artifacts to the `model/` folder

### 3. Run the Server

```bash
uvicorn main:app --reload
```

The application will be available at:

- **Web App**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## 📊 Dataset Features

The model uses the following features from the California Housing Dataset:

| Feature    | Description                                |
| ---------- | ------------------------------------------ |
| MedInc     | Median income in block group (in $10,000s) |
| HouseAge   | Median house age in block group (years)    |
| AveRooms   | Average number of rooms per household      |
| AveBedrms  | Average number of bedrooms per household   |
| Population | Block group population                     |
| AveOccup   | Average number of household members        |
| Latitude   | Block group latitude (32° - 42°)           |
| Longitude  | Block group longitude (-125° - -114°)      |

## 🌐 API Endpoints

| Method | Endpoint             | Description             |
| ------ | -------------------- | ----------------------- |
| GET    | `/`                  | Web interface           |
| GET    | `/health`            | Health check            |
| GET    | `/features`          | Get feature information |
| GET    | `/docs`              | Interactive API docs    |
| POST   | `/predict`           | Make a prediction       |
| GET    | `/sample-prediction` | Get sample prediction   |

### Example API Request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "MedInc": 8.3252,
    "HouseAge": 41,
    "AveRooms": 6.984,
    "AveBedrms": 1.024,
    "Population": 322,
    "AveOccup": 2.556,
    "Latitude": 37.88,
    "Longitude": -122.23
  }'
```

## ☁️ Deploy to Render

### Option 1: Using render.yaml (Recommended)

1. Push your code to GitHub
2. Go to [Render Dashboard](https://dashboard.render.com)
3. Click **New** → **Blueprint**
4. Connect your GitHub repository
5. Render will auto-detect `render.yaml` and deploy

### Option 2: Manual Deployment

1. Go to [Render Dashboard](https://dashboard.render.com)
2. Click **New** → **Web Service**
3. Connect your GitHub repository
4. Configure:
   - **Build Command**: `pip install -r requirements.txt && python model/train_model.py`
   - **Start Command**: `uvicorn main:app --host 0.0.0.0 --port $PORT`
5. Click **Create Web Service**

## 📈 Model Performance

The Gradient Boosting model achieves:

- **R² Score**: ~0.80 (explains 80% of variance)
- **RMSE**: ~$50,000

Note: Predictions are based on 1990 census data. Actual prices may vary significantly.

## 🔧 Technology Stack

- **Backend**: FastAPI, Python 3.11
- **ML**: scikit-learn, NumPy
- **Frontend**: HTML5, CSS3, JavaScript
- **Deployment**: Render.com

## 📝 License

MIT License - feel free to use for educational purposes.

## 👨‍💻 Author

Built as a CSC415 AI Practical Project
