from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
import joblib
import os
import numpy as np

app = FastAPI()

MODEL_FILE = "iris_model.pkl"

# Train and save model if not already saved
def train_and_save_model():
    iris = load_iris()
    X, y = iris.data, iris.target
    model = RandomForestClassifier()
    model.fit(X, y)
    joblib.dump(model, MODEL_FILE)

# Check if model exists, else train
if not os.path.exists(MODEL_FILE):
    train_and_save_model()

# Load model
model = joblib.load(MODEL_FILE)
iris_classes = ["Setosa", "Versicolor", "Virginica"]

@app.get("/", response_class=HTMLResponse)
async def form_get():
    return """
    <!DOCTYPE html>
    <html>
    <head><title>Iris Flower Prediction</title></head>
    <body>
        <h2>Iris Flower Prediction</h2>
        <form method="post">
            <label>Sepal Length:</label><input type="number" step="any" name="sepal_length" required><br>
            <label>Sepal Width:</label><input type="number" step="any" name="sepal_width" required><br>
            <label>Petal Length:</label><input type="number" step="any" name="petal_length" required><br>
            <label>Petal Width:</label><input type="number" step="any" name="petal_width" required><br>
            <button type="submit">Predict</button>
        </form>
    </body>
    </html>
    """

@app.post("/", response_class=HTMLResponse)
async def form_post(
    sepal_length: float = Form(...),
    sepal_width: float = Form(...),
    petal_length: float = Form(...),
    petal_width: float = Form(...)
):
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(input_data)[0]
    result = iris_classes[prediction]

    return f"""
    <!DOCTYPE html>
    <html>
    <head><title>Iris Flower Prediction</title></head>
    <body>
        <h2>Iris Flower Prediction</h2>
        <form method="post">
            <label>Sepal Length:</label><input type="number" step="any" name="sepal_length" value="{sepal_length}" required><br>
            <label>Sepal Width:</label><input type="number" step="any" name="sepal_width" value="{sepal_width}" required><br>
            <label>Petal Length:</label><input type="number" step="any" name="petal_length" value="{petal_length}" required><br>
            <label>Petal Width:</label><input type="number" step="any" name="petal_width" value="{petal_width}" required><br>
            <button type="submit">Predict</button>
        </form>
        <h3>Prediction: {result}</h3>
    </body>
    </html>
    """
