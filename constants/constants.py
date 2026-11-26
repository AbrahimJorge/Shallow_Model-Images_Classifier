from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = BASE_DIR / "dataset"
RESULTS_DIR = BASE_DIR / "results_output"
IMAGE_SIZE = (128, 128)  # largura, altura; altere para (128, 128) se necessário
TEST_SIZE = 0.20
RANDOM_STATE = 42
MODELS_LIST = ["decision_tree", "random_forest", "logistic_regression", "knn", "svc"]
CLASS_NAMES = ["Defeito", "OK"]  # 0 = defeito, 1 = OK

DEF_ITENS = "./dataset/def_front"
OK_ITENS = "./dataset/ok_front"


MODEL = [Path("./models/decision_tree.pkl"), 
         Path("./models/random_forest.pkl"),
         Path("./models/logistic_regression.pkl"),
         Path("./models/knn.pkl"),
         Path("./models/svc.pkl")]

CLASSES = {0: "Defeito", 1: "OK"}

LEN_TRAIN = (128, 128)

WIDTH = 128
HEIGHT = 128
