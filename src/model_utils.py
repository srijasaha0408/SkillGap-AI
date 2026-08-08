import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor


def load_data():

    df = pd.read_csv("data/student_data_clean.csv")

    X = df.drop(["Student_ID", "Readiness_Score"], axis=1)

    y = df["Readiness_Score"]

    return X, y


def split_data(X, y):

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )


def train_models(X_train, y_train):

    linear_model = LinearRegression()

    linear_model.fit(X_train, y_train)

    tree_model = DecisionTreeRegressor(
        random_state=42
    )

    tree_model.fit(X_train, y_train)

    forest_model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    forest_model.fit(X_train, y_train)

    return (
        linear_model,
        tree_model,
        forest_model
    )


def make_predictions(
    linear_model,
    tree_model,
    forest_model,
    X_test
):

    linear_predictions = linear_model.predict(X_test)

    tree_predictions = tree_model.predict(X_test)

    forest_predictions = forest_model.predict(X_test)

    return (
        linear_predictions,
        tree_predictions,
        forest_predictions
    ) 