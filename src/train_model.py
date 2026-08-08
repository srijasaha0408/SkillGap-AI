from model_utils import (
    load_data,
    split_data,
    train_models,
    make_predictions
)

print("=" * 50)
print("MODEL TRAINING")
print("=" * 50)

X, y = load_data()

X_train, X_test, y_train, y_test = split_data(
    X,
    y
)

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)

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

print("\nLinear Regression Predictions:")
print(linear_predictions[:5])

print("\nDecision Tree Predictions:")
print(tree_predictions[:5])

print("\nRandom Forest Predictions:")
print(forest_predictions[:5])

print("\nAll Models Trained Successfully!") 