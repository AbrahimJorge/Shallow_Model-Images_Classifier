from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from constants.constants import CLASS_NAMES


def generate_confusion_matrix(model_name, y_test, y_pred, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, labels=[0, 1], display_labels=CLASS_NAMES,
        cmap="Blues", values_format="d"
    )
    plt.title(f"Matriz de confusão - {model_name}")
    plt.tight_layout()
    plt.savefig(output_dir / f"confusao_{model_name}.png", dpi=170)
    plt.close()
