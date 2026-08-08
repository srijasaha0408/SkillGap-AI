import joblib
import numpy as np

from pathlib import Path

from sklearn.metrics import r2_score

from model_utils import (
    load_data,
    split_data,
    train_models,
    make_predictions
)

print("=" * 50)
print("SAVE BEST MODEL")
print("=" * 50)

X, y = load_data()

X_train, X_test, y_train, y_test = split_data(
    X,
    y
)

linear_model, tree_model, forest_model = train_models(
    X_train,
    y_train
)

linear_predictions, tree_predictions, forest_predictions = make_predictions(
    linear_model,
    tree_model,
    forest_model,
    X_test
)

models = [
    ("Linear Regression", linear_model, linear_predictions),
    ("Decision Tree", tree_model, tree_predictions),
    ("Random Forest", forest_model, forest_predictions)
]

best_model = None
best_model_name = ""
best_r2 = float("-inf")

for model_name, model, predictions in models:

    r2 = r2_score(
        y_test,
        predictions
    )

    if r2 > best_r2:

        best_r2 = r2
        best_model = model
        best_model_name = model_name

models_dir = Path("models")
models_dir.mkdir(exist_ok=True)

model_path = models_dir / "best_model.pkl"

joblib.dump(
    best_model,
    model_path
)

print("\nBest Model :", best_model_name)
print("R2 Score   :", round(best_r2, 3))
print("Model Saved Successfully!")
print(f"Location : {model_path}") 