#!/usr/bin/env python3
"""
Exporta modelos YOLO ya configurados a un formato optimizado para inferencia
(NCNN por defecto; ONNX también soportado), como insumo para comparar un
"modelo optimizado" contra los .pt originales (Parte 3 de PROMPT_fase_final.md).

**La forma de entrada importa.** Un export tiene forma fija (`--imgsz`), y
Ultralytics la impone siempre (un `imgsz` pasado después a `predict()` se
ignora). Un `.pt` procesa un cuadro de 1024x576 a 384x640 y un recorte de
801x199 a 160x640; si el export se hace con el default cuadrado 640x640, el
modelo recibe una imagen con 44 %–75 % de relleno gris y detecta distinto que
el `.pt`. Exportá con la forma real de lo que vas a inferir:

    --imgsz 384,640   cuadros completos de 1024x576
    --imgsz 160,640   recorte de ROI (--crop-roi) de ~801x199

El archivo (ONNX) o directorio (NCNN) resultante queda junto a los pesos
originales, dentro de `paths.models`, y trae un `export_info.json` con las
versiones exactas de ultralytics/ncnn/torch usadas. Para correr un benchmark
sobre el resultado, agregá una entrada a `detection.exported_models` en
config.yaml y pasá su `id` con `--models`.

Uso:
    python scripts/export_models.py --models yolov8n,yolov8s --imgsz 384,640
    python scripts/export_models.py --models yolov8s --imgsz 160,640 --tag crop
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime
from typing import List, Union

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
from ultralytics import YOLO

from src.utils.export_info import read_export_input_shape

_ALLOWED_FORMATS = ("ncnn", "onnx")


def parse_imgsz(text: str) -> Union[int, List[int]]:
    """
    Interpreta `--imgsz`: `"640"` -> 640 (cuadrado), `"384,640"` -> `[384, 640]`
    (alto, ancho).

    Excepciones:
        argparse.ArgumentTypeError: si no son uno o dos enteros positivos.
    """
    try:
        values = [int(v) for v in text.split(",")]
    except ValueError:
        values = []
    if len(values) not in (1, 2) or any(v <= 0 for v in values):
        raise argparse.ArgumentTypeError(f"--imgsz debe ser N o ALTO,ANCHO (enteros positivos); se recibió '{text}'.")
    return values[0] if len(values) == 1 else values


def parse_args() -> argparse.Namespace:
    """Define y parsea los argumentos de línea de comandos del script."""
    parser = argparse.ArgumentParser(description="Exporta modelos YOLO a un formato optimizado.")
    parser.add_argument(
        "--models", type=str, required=True,
        help="model_ids separados por coma (ej. yolov8n,yolov8s), tal como aparecen "
             "en config.detection.models.",
    )
    parser.add_argument(
        "--format", type=str, default="ncnn", choices=_ALLOWED_FORMATS,
        help="Formato de exportación (default: ncnn).",
    )
    parser.add_argument(
        "--imgsz", type=parse_imgsz, default=640,
        help="Forma de entrada FIJA del export: N (cuadrado) o ALTO,ANCHO. Default: 640, que NO es "
             "la forma real de un cuadro de 1024x576 (384,640) ni de un recorte de ROI (160,640).",
    )
    parser.add_argument(
        "--tag", type=str, default=None,
        help="Sufijo para el nombre de salida (ej. 'crop' -> yolov8s_crop_ncnn_model), para poder "
             "tener varios exports del mismo modelo con formas distintas sin pisarse.",
    )
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Ruta al config.yaml.")
    return parser.parse_args()


def load_config(path: str) -> dict:
    """Carga el archivo de configuración YAML del proyecto."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_weights_path(config: dict, model_id: str) -> str:
    """
    Busca `model_id` entre `detection.models` (nunca entre
    `exported_models`: no tiene sentido re-exportar algo ya exportado) y
    retorna la ruta a sus pesos `.pt` dentro de `paths.models`.

    Retorna:
        str

    Excepciones:
        ValueError: si `model_id` no existe en `detection.models`.
    """
    models_dir = config.get("paths", {}).get("models", "models/")
    for m in config.get("detection", {}).get("models", []):
        if m["id"] == model_id:
            return os.path.join(models_dir, m["weights"])
    raise ValueError(f"model_id '{model_id}' no existe en config.detection.models.")


def _sha256(path: str) -> str:
    """SHA-256 de un archivo, para dejar registro de exactamente qué pesos se exportaron."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _library_versions(fmt: str) -> dict:
    """Versiones exactas de las bibliotecas que intervienen en el export, para reproducirlo."""
    import torch
    import ultralytics

    versions = {"ultralytics": ultralytics.__version__, "torch": torch.__version__}
    modules = {"ncnn": ("ncnn", "pnnx"), "onnx": ("onnx", "onnxruntime")}[fmt]
    for name in modules:
        try:
            versions[name] = __import__(name).__version__
        except (ImportError, AttributeError):
            versions[name] = None
    return versions


def export_one(weights_path: str, model_id: str, fmt: str, imgsz: Union[int, List[int]], tag: str) -> str:
    """
    Exporta `weights_path` y deja el resultado junto a los pesos originales.

    Se exporta desde una **copia temporal** de los pesos: Ultralytics nombra
    la salida a partir del archivo de pesos y la escribe sin preguntar, así
    que exportar dos formas del mismo modelo directamente sobre `models/`
    pisaría la primera.

    El tag va **antes** de `_ncnn_model`: Ultralytics decide el formato al
    cargar buscando esa subcadena literal en el nombre, así que
    `yolov8s_ncnn_crop_model` no se reconoce como NCNN (`TypeError: not a
    supported model format`) y `yolov8s_crop_ncnn_model` sí.

    Retorna:
        str: ruta final del export (directorio para NCNN, archivo para ONNX).
    """
    models_dir = os.path.dirname(weights_path) or "."
    stem = os.path.splitext(os.path.basename(weights_path))[0]
    suffix = f"_{tag}" if tag else ""

    with tempfile.TemporaryDirectory(prefix="export_", dir=models_dir) as tmp_dir:
        tmp_weights = os.path.join(tmp_dir, os.path.basename(weights_path))
        shutil.copy2(weights_path, tmp_weights)

        exported = YOLO(tmp_weights).export(format=fmt, imgsz=imgsz)

        if fmt == "ncnn":
            final_path = os.path.join(models_dir, f"{stem}{suffix}_ncnn_model")
        else:
            final_path = os.path.join(models_dir, f"{stem}{suffix}.onnx")
        if os.path.isdir(final_path):
            shutil.rmtree(final_path)
        elif os.path.isfile(final_path):
            os.remove(final_path)
        shutil.move(str(exported), final_path)

    export_shape = read_export_input_shape(final_path)
    info = {
        "model_id": model_id,
        "source_weights": os.path.basename(weights_path),
        "source_weights_sha256": _sha256(weights_path),
        "format": fmt,
        "imgsz_requested": imgsz,
        "input_shape_effective": export_shape,
        "libraries": _library_versions(fmt),
        "exported_at": datetime.now().isoformat(timespec="seconds"),
    }
    if os.path.isdir(final_path):
        with open(os.path.join(final_path, "export_info.json"), "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2, ensure_ascii=False)
    return final_path


def main() -> None:
    """Punto de entrada principal."""
    args = parse_args()
    config = load_config(args.config)

    requested = [m.strip() for m in args.models.split(",") if m.strip()]
    if not requested:
        print("✗ No se especificó ningún model_id en --models.")
        sys.exit(1)

    any_failed = False
    for model_id in requested:
        try:
            weights_path = resolve_weights_path(config, model_id)
        except ValueError as exc:
            print(f"✗ {exc}")
            any_failed = True
            continue

        print(f"⏳ Exportando {model_id} ({weights_path}) a {args.format} (imgsz={args.imgsz})...")
        try:
            final_path = export_one(weights_path, model_id, args.format, args.imgsz, args.tag)
        except Exception as exc:
            print(f"✗ Error exportando {model_id}: {exc}")
            any_failed = True
            continue

        shape = read_export_input_shape(final_path)
        shape_txt = f" | forma de entrada fija: {shape}" if shape else ""
        print(f"✓ {model_id} exportado: {final_path}{shape_txt}")
        versions = _library_versions(args.format)
        print("  versiones: " + ", ".join(f"{k} {v}" for k, v in versions.items() if v))

    if any_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
