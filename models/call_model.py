from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build_model(name: str, random_state: int):
    factories = {
        "decision_tree": lambda: DecisionTreeClassifier(random_state=random_state),
        "random_forest": lambda: RandomForestClassifier(n_estimators=100, random_state=random_state),
        "logistic_regression": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, random_state=random_state)
        ),
        "knn": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "svc": lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf")),
    }
    if name not in factories:
        raise ValueError(f"Modelo desconhecido: {name}. Opções: {list(factories)}")
    
    return factories[name]()


def call_model(model, X_train, y_train, X_test, random_state=42):
    estimator = build_model(model, random_state)
    estimator.fit(X_train, y_train)

    return estimator.predict(X_test), estimator
