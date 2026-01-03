"""
House Price Prediction Model Training Script
Uses California Housing Dataset from sklearn
"""

import pickle
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error


def load_data():
    """Load California Housing Dataset"""
    print("Loading California Housing Dataset...")
    housing = fetch_california_housing()
    X = housing.data
    y = housing.target
    feature_names = housing.feature_names

    print(f"Dataset shape: {X.shape}")
    print(f"Features: {feature_names}")
    print(f"Target: Median house value (in $100,000s)")

    return X, y, feature_names


def preprocess_data(X, y):
    """Split and scale the data"""
    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"Training set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def train_model(X_train, y_train):
    """Train Gradient Boosting Regressor model"""
    print("\nTraining Gradient Boosting Regressor...")

    model = GradientBoostingRegressor(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
    )

    model.fit(X_train, y_train)
    print("Model training complete!")

    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate model performance"""
    print("\nEvaluating model...")

    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"Root Mean Squared Error: ${rmse * 100000:.2f}")
    print(f"Mean Absolute Error: ${mae * 100000:.2f}")
    print(f"R² Score: {r2:.4f}")

    return {"rmse": rmse, "mae": mae, "r2": r2}


def save_model(model, scaler, feature_names):
    """Save model and scaler to disk"""
    print("\nSaving model and scaler...")

    # Save the model
    with open("model/house_price_model.pkl", "wb") as f:
        pickle.dump(model, f)

    # Save the scaler
    with open("model/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    # Save feature names for reference
    with open("model/feature_names.pkl", "wb") as f:
        pickle.dump(feature_names, f)

    print("Model saved to model/house_price_model.pkl")
    print("Scaler saved to model/scaler.pkl")
    print("Feature names saved to model/feature_names.pkl")


def main():
    """Main training pipeline"""
    print("=" * 50)
    print("House Price Prediction Model Training")
    print("=" * 50)

    # Load data
    X, y, feature_names = load_data()

    # Preprocess data
    X_train, X_test, y_train, y_test, scaler = preprocess_data(X, y)

    # Train model
    model = train_model(X_train, y_train)

    # Evaluate model
    metrics = evaluate_model(model, X_test, y_test)

    # Save model and scaler
    save_model(model, scaler, feature_names)

    print("\n" + "=" * 50)
    print("Training pipeline complete!")
    print("=" * 50)

    return model, scaler, metrics


if __name__ == "__main__":
    main()
