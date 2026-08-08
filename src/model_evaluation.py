import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from model_utils import (
    load_data,
    split_data,
    train_models,
    make_predictions
)

print("=" * 50)
print("MODEL EVALUATION")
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

results = []

models = [
    ("Linear Regression", linear_model, linear_predictions),
    ("Decision Tree", tree_model, tree_predictions),
    ("Random Forest", forest_model, forest_predictions)
]

best_model = None
best_model_name = ""
best_r2 = float("-inf")

for model_name, model, predictions in models:

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    mse = mean_squared_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        y_test,
        predictions
    )

    results.append({
        "Model": model_name,
        "MAE": round(mae, 3),
        "MSE": round(mse, 3),
        "RMSE": round(rmse, 3),
        "R2 Score": round(r2, 3)
    })

    if r2 > best_r2:
        best_r2 = r2
        best_model = model
        best_model_name = model_name

results_df = pd.DataFrame(results)

print("\nEvaluation Results\n")
print(results_df)

print("\nBest Model:")
print(best_model_name)

print("\nBest R2 Score:")
print(round(best_r2, 3)) 