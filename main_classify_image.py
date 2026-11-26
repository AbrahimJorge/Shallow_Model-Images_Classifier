from pathlib import Path
import joblib

from constants.constants import *
from functions.functions import *

def main():            
    print("Selecione uma imagem...")
    path = select_image()
    print(f"\nImagem selecionada: {Path(path).name}\n")

    if not path:
        print("Nenhuma imagem selecionada.")
        return
            
    for model in range(len(MODEL)):
        print("=================================================")
        if not MODEL[model].is_file():
            print(f"ERRO: Modelo não encontrado: {MODEL[model]}")
            print("Copie random_forest.pkl para a mesma pasta deste arquivo.")
            return

        try:
            model_test = joblib.load(MODEL[model])
            result = image_classifier(model_test, path)

            print(f"Modelo: {MODELS_LIST[model]}")
            print(f"Classificação: {result}\n")
            
        except Exception as erro:
            print(f"ERRO: {erro}")


if __name__ == "__main__":
    main()
