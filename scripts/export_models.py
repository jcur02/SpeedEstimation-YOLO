#!/usr/bin/env python3
"""
Exporta modelos YOLO ya configurados a un formato optimizado para inferencia
(NCNN por defecto; ONNX también soportado), como insumo para comparar un
"modelo optimizado" contra los .pt originales (Parte 3 de PROMPT_fase_final.md).

El archivo (ONNX) o directorio (NCNN) resultante queda junto a los pesos
originales, dentro de `paths.models`. Para correr un benchmark sobre el
resultado, agregá una entrada a `detection.exported_models` en config.yaml
(ver el ejemplo comentado ahí) y pasá su `id` con `--models`.

Uso:
    python scripts/export_models.py --models yolov8n,yolov8s
    python scripts/export_models.py --models yolov8n --format onnx --imgsz 640
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
from ultralytics import YOLO

_ALLOWED_FORMATS = ("ncnn", "onnx")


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
    parser.add_argument("--imgsz", type=int, default=640, help="Tamaño de imagen del export (default: 640).")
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
            # Si weights_path no existe localmente, Ultralytics lo descarga primero
            # (mismo comportamiento que VehicleDetector al cargar un modelo normal).
            model = YOLO(weights_path)
            exported_path = model.export(format=args.format, imgsz=args.imgsz)
        except Exception as exc:
            print(f"✗ Error exportando {model_id}: {exc}")
            any_failed = True
            continue

        print(f"✓ {model_id} exportado: {exported_path}")

    if any_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
