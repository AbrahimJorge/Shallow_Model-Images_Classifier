from pathlib import Path
import cv2
import numpy as np
from constants.constants import DATASET_DIR, IMAGE_SIZE


def find_class_directories(base_dir: Path = DATASET_DIR):
    """Busca exatamente os diretórios de classes, independentemente dos níveis internos."""
    if not base_dir.is_dir():
        raise FileNotFoundError(f"Pasta do dataset não encontrada: {base_dir}")
    def_dirs = sorted(p for p in base_dir.rglob("def_front") if p.is_dir())
    ok_dirs = sorted(p for p in base_dir.rglob("ok_front") if p.is_dir())
    if len(def_dirs) != 1 or len(ok_dirs) != 1:
        raise RuntimeError(
            f"Esperava 1 pasta def_front e 1 ok_front; encontrei {len(def_dirs)} e {len(ok_dirs)}. "
            f"Verifique: {base_dir}"
        )
    
    return def_dirs[0], ok_dirs[0]

def load_data(base_dir: Path = DATASET_DIR, image_size=IMAGE_SIZE):
    """Lê imagens, converte em cinza e redimensiona. O resultado ainda é 3D."""
    defective_dir, ok_dir = find_class_directories(base_dir)
    arrays, labels = [], []
    for folder, label in ((defective_dir, 0), (ok_dir, 1)):
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpeg", ".jpg", ".png"})
        if not files:
            raise RuntimeError(f"Nenhuma imagem em: {folder}")
        print(f"{folder.name}: {len(files)} arquivos")
        for file in files:
            image = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"Não foi possível abrir: {file}")
            image = cv2.resize(image, image_size, interpolation=cv2.INTER_AREA)
            arrays.append(image)
            labels.append(label)

    X = np.stack(arrays).astype(np.uint8)
    y = np.asarray(labels, dtype=np.int64)
    print(f"Imagens: {X.shape}; rótulos: {y.shape}")

    return X, y
