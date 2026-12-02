
import time

from sklearn.model_selection import train_test_split
from sklearn.ensemble import ExtraTreesClassifier


def prepare_data(df, config):

    features = config["data"]["features"]
    target = config["data"]["target"]

    X = df[features]
    y = df[target]

    return train_test_split(
        X,
        y,
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"],
        stratify=y
    )


def train_model(X_train, y_train, config):

    algorithm = config["model"]["algorithm"]

    if algorithm != "ExtraTreesClassifier":
        raise ValueError(
            f"Unsupported algorithm: {algorithm}"
        )

    parameters = config["model"]["parameters"]

    model = ExtraTreesClassifier(
        **parameters
    )

    start = time.perf_counter()

    model.fit(
        X_train,
        y_train
    )

    training_time = (
        time.perf_counter() - start
    )

    return model, training_time
