import numpy as np
from sklearn.model_selection import train_test_split
from constants.constants import TEST_SIZE, RANDOM_STATE


def train_test(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    X_train = X_train.reshape(len(X_train), -1).astype(np.float32) / 255.0
    X_test = X_test.reshape(len(X_test), -1).astype(np.float32) / 255.0
    print(f"Treino: {X_train.shape}; Teste: {X_test.shape}")
    return X_train, X_test, y_train, y_test
