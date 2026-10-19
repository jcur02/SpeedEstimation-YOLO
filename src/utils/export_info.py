"""
Forma de entrada de los modelos exportados (NCNN, ONNX, ...) y comprobación
de que coincide con la que el pipeline realmente necesita.

Un modelo exportado tiene una forma de entrada **fija** (`imgsz` al exportar),
y Ultralytics la impone siempre: `BasePredictor.setup_source` sobrescribe
`args.imgsz` con la de la metadata del export, así que un `imgsz` pasado a
`predict()`/`track()` se ignora. Un `.pt`, en cambio, usa forma dinámica
(letterbox con relleno mínimo hasta múltiplo del stride). Si el export se
hizo con una forma distinta de la que el `.pt` usaría para esa misma
entrada —p. ej. 640x640 para un cuadro de 1024x576, que el `.pt` procesa a
384x640—, el modelo recibe una imagen con mucho relleno gris, y las
detecciones cambian respecto al `.pt` sin que nada falle ni avise. Este
módulo existe para que eso avise.
"""
import math
import os
from typing import List, Optional, Tuple

import yaml

_STRIDE = 32


def read_export_input_shape(weights_path: str) -> Optional[List[int]]:
    """
    Lee la forma de entrada fija `[alto, ancho]` de un export desde su
    `metadata.yaml` (los exports a directorio, como NCNN, lo traen).

    Parámetros:
        weights_path (str): ruta a los pesos tal como se le pasan a `YOLO()`.

    Retorna:
        list[int] | None: `[alto, ancho]`, o None si `weights_path` no es un
        directorio con metadata (un `.pt`, o un export a archivo único como
        ONNX, cuya metadata va embebida y no se lee acá).
    """
    metadata_path = os.path.join(weights_path, "metadata.yaml")
    if not os.path.isdir(weights_path) or not os.path.isfile(metadata_path):
        return None
    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            imgsz = (yaml.safe_load(f) or {}).get("imgsz")
    except (OSError, yaml.YAMLError):
        return None
    if isinstance(imgsz, int):
        return [imgsz, imgsz]
    if isinstance(imgsz, (list, tuple)) and len(imgsz) == 2:
        return [int(imgsz[0]), int(imgsz[1])]
    return None


def natural_input_shape(height: int, width: int, imgsz: int = 640) -> Tuple[int, int]:
    """
    Forma `(alto, ancho)` a la que un `.pt` procesaría una entrada de
    `height` x `width`: mismo cálculo que el letterbox con `auto=True` de
    Ultralytics (escala para que el lado mayor llegue a `imgsz`, y relleno
    mínimo hasta el múltiplo de 32 siguiente).

    Ejemplos con `imgsz=640`: 576x1024 -> (384, 640); 199x801 -> (160, 640).

    Retorna:
        tuple[int, int]: `(alto, ancho)`.
    """
    scale = min(imgsz / height, imgsz / width)
    unpad_h, unpad_w = round(height * scale), round(width * scale)
    pad_h, pad_w = (imgsz - unpad_h) % _STRIDE, (imgsz - unpad_w) % _STRIDE
    return unpad_h + pad_h, unpad_w + pad_w


def shape_mismatch_warning(
    model_label: str, export_shape: Optional[List[int]], height: int, width: int, imgsz: int = 640,
) -> Optional[str]:
    """
    Mensaje de advertencia si la forma fija del export difiere de la que el
    `.pt` usaría para una entrada de `height` x `width`.

    Retorna:
        str | None: la advertencia, o None si coinciden o si no se conoce la
        forma del export.
    """
    if export_shape is None:
        return None
    natural = natural_input_shape(height, width, imgsz)
    if tuple(export_shape) == natural:
        return None
    return (
        f"El export de {model_label} tiene forma de entrada fija {export_shape}, pero para una entrada "
        f"de {height}x{width} un .pt usaría {list(natural)}. Ultralytics igual rellena con padding hasta "
        f"la forma fija: las detecciones cambian respecto al .pt y se gasta cómputo en el relleno. "
        f"Re-exportá con: python scripts/export_models.py --imgsz {natural[0]},{natural[1]} ..."
    )
