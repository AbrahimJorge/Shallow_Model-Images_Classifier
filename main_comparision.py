import time

from constants.constants import MODELS_LIST, RANDOM_STATE, RESULTS_DIR
from dataset import load_data
from models.train_test import train_test
from models.call_model import call_model
from results.metrics import generate_metrics
from results.confusion_matrix import generate_confusion_matrix
from functions.model_generation import generate_model


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test(X, y)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    for name in MODELS_LIST:
        print(f"\n{'=' * 18} {name} {'=' * 18}")
        start = time.perf_counter()
        seconds = time.perf_counter() - start

        y_pred, model = call_model(name, X_train, y_train, X_test, random_state=RANDOM_STATE)
        values = generate_metrics(name, y_test, y_pred)
        values["tempo_segundos"] = round(seconds, 3)
        records.append(values)

        generate_confusion_matrix(name, y_test, y_pred, RESULTS_DIR)

        generate_model(model, name)

if __name__ == "__main__":
    main()
