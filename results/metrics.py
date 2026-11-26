from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from constants.constants import CLASS_NAMES


def generate_metrics(model_name, y_test, y_pred):
    values = {
        "modelo": model_name,
        "acuracia": accuracy_score(y_test, y_pred),
        "precisao_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_defeito": f1_score(y_test, y_pred, pos_label=0, zero_division=0),
    }
    print("\n" + model_name)
    print(classification_report(y_test, y_pred, labels=[0, 1], target_names=CLASS_NAMES, zero_division=0))
    return values
