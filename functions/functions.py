import math
import cv2
import numpy as np

from tkinter import Tk, filedialog
from constants.constants import *


def select_image():
    window = Tk()
    window.withdraw()
    window.attributes("-topmost", True)

    try:
        return filedialog.askopenfilename(
            parent=window,
            title="Selecione a imagem para classificar",
            filetypes=[
                ("Imagens", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                ("Todos os arquivos", "*.*"),
            ],
        )
    
    finally:
        window.destroy()


def len_verify(model):
    quantity = int(model.n_features_in_)
    if LEN_TRAIN is not None:
        width, height = LEN_TRAIN
    else:
        side = math.isqrt(quantity)
        if side * side != quantity:
            raise ValueError(
                f"O modelo usa {quantity} características. "
                "Defina TAMANHO_TREINO = (WIDTH, HEIGHT) com os valores "
                "do constants.py usados no treinamento."
            )
        width = height = side

    if width * height != quantity:
        raise ValueError(
            f"Tamanho incompatível: {width}x{height} = {width * height}; "
            f"modelo espera {quantity} características."
        )
    
    return width, height


def image_classifier(model, image_path):
    image = np.fromfile(image_path, dtype=np.uint8)
    img = cv2.imdecode(image, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("Não foi possível abrir a imagem selecionada.")
    
    imag_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    width, height = len_verify(model)
    resize_img = cv2.resize(imag_gray, (width, height))

    input_img = resize_img.reshape(1, -1).astype(np.float32)
    input_img = int(model.predict(input_img)[0])

    return CLASSES.get(input_img, f"Classe desconhecida ({input_img})")
