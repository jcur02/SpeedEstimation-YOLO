#!/usr/bin/env python3
"""
Benchmark comparativo de seguimiento: corre la matriz completa de modelos x
trackers (por defecto 5 modelos x 2 trackers = 10 corridas) sobre un mismo
video, y compara ByteTrack contra BoTSORT empíricamente.

Uso:
    python scripts/run_tracking_benchmark.py
    python scripts/run_tracking_benchmark.py --models yolov8n --max-frames 300
"""
import argparse
import glob
import json
import logging
import os
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.tracking.tracker import VehicleTracker
from src.tracking.quality import TrackingQuality
from src.utils.metrics import (
    SystemMetrics, TemperatureSampler, read_cpu_temp_c, read_swap_used_mb,
    read_throttled, snapshot_platform_info,
)
from src.utils.roi import ROIFilter, load_roi

logger = logging.getLogger(__name__)

_VALID_TRACKERS = ("bytetrack", "botsort")
# Estimación gruesa de ms/frame (detección + asociación) en CPU, solo para
# mostrar un tiempo total aproximado antes de confirmar. El valor real de
# cada corrida se ve en su propia barra de progreso.
_ASSUMED_MS_PER_FRAME = 150.0


def setup_tracking_logging(results_dir: str) -> None:
    """
    Configura el logging en nivel INFO para el benchmark de seguimiento, con
    salida a consola y a `tracking.log` dentro de `results_dir`, separado de
    `benchmark.log`, `preview.log` y `roi.log`.

    Parámetros:
        results_dir (str): directorio donde se guardará el log.

    Retorna:
        None
    """
    os.makedirs(results_dir, exist_ok=True)
    log_path = os.path.join(results_dir, "tracking.log")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def parse_args() -> argparse.Namespace:
    """
    Define y parsea los argumentos de línea de comandos del script.

    Retorna:
        argparse.Namespace: argumentos parseados.
    """
    parser = argparse.ArgumentParser(
        description="Benchmark comparativo de seguimiento: modelos x trackers."
    )
    parser.add_argument(
        "--video", type=str, default=None,
        help="Ruta al video de prueba. Si no se pasa, se busca automáticamente "
             "el primer .mp4 en data/videos/.",
    )
    parser.add_argument(
        "--config", type=str, default="config/config.yaml",
        help="Ruta al archivo de configuración (default: config/config.yaml).",
    )
    parser.add_argument(
        "--models", type=str, default=None,
        help="Lista de model_ids separados por coma (ej. yolov8n,yolo11n). "
             "Si no se pasa, se evalúan todos los del config.",
    )
    parser.add_argument(
        "--trackers", type=str, default="bytetrack,botsort",
        help="Lista de trackers separados por coma a comparar (default: bytetrack,botsort).",
    )
    parser.add_argument(
        "--conf", type=float, default=None,
        help="Sobreescribe el umbral de confianza.",
    )
    parser.add_argument(
        "--device", type=str, default=None, choices=["cpu", "cuda"],
        help="Sobreescribe el dispositivo de inferencia (cpu o cuda).",
    )
    parser.add_argument(
        "--max-frames", type=int, default=None,
        help="Limita cuántos frames procesar por corrida (para pruebas rápidas).",
    )
    parser.add_argument(
        "--fps", type=float, default=None,
        help="Fuerza los FPS del video si los reporta mal (0 o negativos).",
    )
    parser.add_argument(
        "--no-save-tracks", action="store_true",
        help="No escribe los JSON de trayectorias en results/tracks/.",
    )
    parser.add_argument(
        "--roi", action="store_true",
        help="Activa el filtrado por región de interés (requiere haberla marcado con select_roi.py).",
    )
    parser.add_argument(
        "--roi-file", type=str, default=None,
        help="Ruta del archivo de ROI a usar. A diferencia de run_benchmark.py, pasar "
             "--roi-file por sí solo ya activa la ROI (no hace falta --roi además): acá no "
             "hay un modo intermedio donde tenga sentido cargar un archivo de ROI sin usarlo.",
    )
    parser.add_argument(
        "--imgsz", type=int, default=None,
        help="Tamaño de imagen para track(). Default: no pasar nada nuevo (el implícito de "
             "Ultralytics, 640) — resultados idénticos a los actuales.",
    )
    parser.add_argument(
        "--crop-roi", action="store_true",
        help="Sigue solo sobre el recorte de la ROI (+ márgenes de roi.crop_margin_*_px) en vez "
             "del cuadro completo. Implica la ROI activa (no hace falta --roi además): sin "
             "polígono no hay alrededor de qué recortar.",
    )
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """
    Carga el archivo de configuración YAML del proyecto.

    Retorna:
        dict: configuración cargada.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def find_video(videos_dir: str) -> Optional[str]:
    """
    Busca automáticamente el primer archivo .mp4 disponible en un directorio.

    Retorna:
        str | None: ruta al primer video encontrado (orden alfabético), o
        None si no hay ninguno.
    """
    candidates = sorted(glob.glob(os.path.join(videos_dir, "*.mp4")))
    return candidates[0] if candidates else None


def apply_overrides(config: dict, args: argparse.Namespace) -> dict:
    """
    Aplica los overrides de línea de comandos sobre la configuración cargada.

    Retorna:
        dict: la misma configuración, modificada in-place.
    """
    if args.conf is not None:
        config["detection"]["confidence_threshold"] = args.conf
    if args.device is not None:
        config.setdefault("benchmark", {})["device"] = args.device
    if args.roi:
        config.setdefault("roi", {})["enabled"] = True
    if args.roi_file is not None:
        config.setdefault("roi", {})["file"] = args.roi_file
        config["roi"]["enabled"] = True
    if args.imgsz is not None:
        config.setdefault("benchmark", {})["imgsz"] = args.imgsz
    if args.crop_roi:
        config.setdefault("roi", {})["enabled"] = True
        config["roi"]["crop_inference"] = True
    return config


def resolve_models(config: dict, models_arg: Optional[str]) -> List[dict]:
    """
    Resuelve la lista de modelos a evaluar a partir de `--models`.

    Sin `--models`, corre solo `detection.models` (los de siempre).
    `detection.exported_models` (modelos ya exportados a un formato
    optimizado, ver `scripts/export_models.py`) nunca se corre por
    defecto — solo se vuelve candidato cuando se lo pide explícitamente
    por `--models`, para no alterar ninguna corrida existente.

    Retorna:
        list[dict]: entradas de `detection.models` (y, si se pidieron por
        nombre, de `detection.exported_models`) a evaluar.
    """
    default_models = config["detection"]["models"]
    if models_arg is None:
        return default_models

    available = default_models + config["detection"].get("exported_models", [])
    requested = [m.strip() for m in models_arg.split(",") if m.strip()]
    filtered = [m for m in available if m["id"] in requested]

    missing = set(requested) - {m["id"] for m in filtered}
    if missing:
        print(f"⚠ Aviso: los siguientes model_ids no existen en el config y "
              f"serán ignorados: {', '.join(sorted(missing))}")

    if not filtered:
        print("✗ Ninguno de los model_ids solicitados existe en el config. Abortando.")
        sys.exit(1)

    return filtered


def resolve_trackers(trackers_arg: str, tracker_config_dir: str) -> List[str]:
    """
    Resuelve y valida la lista de trackers a comparar a partir de `--trackers`.

    Retorna:
        list[str]: nombres de tracker válidos y con su YAML presente.
    """
    requested = [t.strip() for t in trackers_arg.split(",") if t.strip()]

    invalid = [t for t in requested if t not in _VALID_TRACKERS]
    if invalid:
        print(f"✗ Tracker(s) no reconocido(s): {', '.join(invalid)}. "
              f"Válidos: {', '.join(_VALID_TRACKERS)}")
        sys.exit(1)

    for tracker_name in requested:
        path = os.path.join(tracker_config_dir, f"{tracker_name}.yaml")
        if not os.path.isfile(path):
            print(f"✗ No se encontró la configuración del tracker '{tracker_name}' en '{path}'.")
            sys.exit(1)

    if not requested:
        print("✗ No se especificó ningún tracker en --trackers.")
        sys.exit(1)

    return requested


def peek_video_info(video_path: str) -> Tuple[int, float, int, int]:
    """
    Abre brevemente un video para leer su metadata, sin procesar frames.

    Retorna:
        tuple[int, float, int, int]: (total_frames, fps, ancho, alto).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"✗ No se pudo abrir el video: {video_path}")
        sys.exit(1)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return total_frames, fps, width, height


def load_detection_summaries(benchmarks_dir: str) -> List[Tuple[str, dict]]:
    """
    Carga los resúmenes de benchmark de detección pura (`summary_*.json`) de
    `results/benchmarks/`, del más reciente al más viejo, omitiendo los
    corruptos. Son los candidatos a baseline para el overhead de seguimiento.

    Retorna:
        list[tuple[str, dict]]: `(ruta, contenido)` por resumen legible.
    """
    candidates: List[Tuple[str, dict]] = []
    for path in sorted(glob.glob(os.path.join(benchmarks_dir, "summary_*.json")), reverse=True):
        try:
            with open(path, "r", encoding="utf-8") as f:
                candidates.append((path, json.load(f)))
        except (OSError, json.JSONDecodeError):
            continue
    return candidates


def find_comparable_baseline(
    candidates: List[Tuple[str, dict]], model_id: str, device: str, crop_inference: bool, frames_processed: int,
) -> Tuple[Optional[Dict[str, Any]], Optional[str], Optional[dict], Optional[str]]:
    """
    Busca el baseline de detección pura más reciente que sea **comparable**
    con una corrida de seguimiento ya medida, para calcular el overhead.

    El overhead es una resta entre dos mediciones de tiempo; solo significa
    algo si ambas miden lo mismo. Se exige que coincidan:
      - `model_id`;
      - `device`: CPU contra CUDA da un overhead sin sentido (hasta negativo);
      - el estado de recorte de ROI: cambia el tamaño de entrada de la red;
      - el número de cuadros medidos: ventanas de largo distinto cubren
        escenas distintas (con y sin vehículos), y los costos de
        postprocesado difieren.
    Un resumen sin la clave `crop_inference` (anterior a esa opción) cuenta
    como sin recorte. Se llama **después** de medir, porque el número de
    cuadros medidos recién se conoce al terminar la corrida.

    Parámetros:
        candidates (list[tuple[str, dict]]): ver `load_detection_summaries`.
        model_id (str): modelo de la corrida de seguimiento.
        device (str): dispositivo de la corrida de seguimiento.
        crop_inference (bool): si la corrida de seguimiento infirió sobre el recorte.
        frames_processed (int): cuadros efectivamente medidos en la corrida de seguimiento.

    Retorna:
        tuple[dict | None, str | None, dict | None, str | None]:
        `(stats, ruta, resumen_completo, None)` si hay un baseline comparable,
        con `stats = {"fps_mean", "inference_ms_mean", "frames_processed",
        "crop_inference"}`; si no, `(None, None, None, descripcion)` donde
        `descripcion` cuenta cómo era el baseline más reciente de ese modelo
        (para poder avisar qué faltó), o None si no hay ninguno de ese modelo.
    """
    closest: Optional[str] = None
    for path, data in candidates:
        for m in data.get("models", []):
            if m.get("model_id") != model_id:
                continue
            m_crop = bool(m.get("crop_inference", False))
            if m.get("device") == device and m_crop == crop_inference and m.get("frames_processed") == frames_processed:
                stats = {
                    "fps_mean": m.get("fps_mean"),
                    "inference_ms_mean": m.get("inference_ms_mean"),
                    "frames_processed": m.get("frames_processed"),
                    "crop_inference": m_crop,
                }
                return stats, path, data, None
            if closest is None:
                closest = (
                    f"device='{m.get('device')}', {'con' if m_crop else 'sin'} recorte de ROI, "
                    f"{m.get('frames_processed')} cuadros"
                )
    return None, None, None, closest


def print_banner(video_path: str, models: List[dict], trackers: List[str],
                  frames_to_process: int, source_fps: float) -> None:
    """
    Imprime la matriz a evaluar y una estimación gruesa del tiempo total.

    Retorna:
        None
    """
    n_combos = len(models) * len(trackers)
    estimated_sec = n_combos * frames_to_process * _ASSUMED_MS_PER_FRAME / 1000.0

    line = "=" * 64
    print(f"\n{line}")
    print("  Benchmark de seguimiento — YOLO + ByteTrack/BoTSORT")
    print(f"  Video: {video_path} ({source_fps:.1f} fps)")
    print(f"  Frames por corrida: {frames_to_process} | Combinaciones: {n_combos}")
    print(f"  Tiempo estimado: ~{estimated_sec / 60:.1f} min "
          f"(estimación gruesa, ~{_ASSUMED_MS_PER_FRAME:.0f} ms/frame asumidos; "
          f"el tiempo real se ve en la barra de progreso de cada corrida)")
    print(line)

    print("\nMatriz a evaluar:")
    for model_cfg in models:
        for tracker_name in trackers:
            print(f"  - {model_cfg['id']} + {tracker_name}")


def _trimmed_mean(values: Any, trim_frac: float = 0.05) -> float:
    """
    Media recortada: descarta la fracción `trim_frac` de valores más bajos y
    más altos antes de promediar, para que uno o dos atípicos no desplacen
    el resultado. Misma definición que `src.detection.benchmark._trimmed_mean`
    (duplicada acá en vez de importada, para no tocar ese módulo), así las
    dos salidas son comparables.

    Parámetros:
        values (array-like): valores a promediar.
        trim_frac (float): fracción a recortar de cada cola (0.05 = 5%).

    Retorna:
        float: media recortada. Si el recorte dejaría 0 o menos valores,
        promedia sin recortar.
    """
    arr = np.sort(np.asarray(values, dtype=np.float64))
    n = len(arr)
    k = int(np.floor(n * trim_frac))
    trimmed = arr[k:n - k] if n - 2 * k > 0 else arr
    return float(np.mean(trimmed))


def run_one_combination(
    model_cfg: dict, tracker_name: str, config: dict, video_path: str,
    frames_to_process: int, source_fps: float, width: int, height: int,
    tracks_dir: str, save_tracks: bool, roi_filter: Optional[Any] = None,
) -> Tuple[Dict[str, Any], VehicleTracker]:
    """
    Corre una combinación (modelo, tracker) completa sobre el video: calienta
    con inferencia real, reinicia el estado del tracker, recorre los frames
    medidos con `tqdm` sincronizando el dispositivo en cada uno, finaliza el
    tracker y calcula sus métricas de calidad.

    Parámetros:
        roi_filter (ROIFilter | None): si no es None, se pasa al
            `VehicleTracker` para que descarte detecciones fuera de la zona
            (ver `VehicleTracker.update`).

    Retorna:
        tuple[dict, VehicleTracker]: (fila de resultados para la tabla
        comparativa, el tracker ya finalizado — por si se necesita inspeccionar).
    """
    # Instancia nueva de VehicleTracker (y por lo tanto de YOLO) para esta
    # combinación exacta: ver la decisión de diseño C en VehicleTracker.
    tracker = VehicleTracker(
        model_cfg["id"], model_cfg["weights"], tracker_name, config, source_fps, roi_filter=roi_filter,
    )
    tracker.source_video = video_path
    tracker.frame_size = (width, height)

    # roi.crop_inference (validado en main(): exige ROI activa). Se fija antes del calentamiento
    # para que éste ejercite la misma forma de entrada que la ventana medida.
    crop_rect = roi_filter.crop_inference_rect() if config.get("roi", {}).get("crop_inference") else None
    tracker.set_crop_rect(crop_rect)

    warmup_frames = config.get("benchmark", {}).get("warmup_frames", 15)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {video_path}")

    inference_times: List[float] = []
    system_samples: List[Dict[str, float]] = []

    # Condiciones de medición (Parte 1.1): capturadas antes del calentamiento y,
    # más abajo, después del último cuadro medido. Fuera de una Raspberry Pi,
    # todo esto queda en None (nunca en 0).
    temp_c_before = read_cpu_temp_c()
    throttled_before = read_throttled()
    swap_used_mb_before = read_swap_used_mb()
    temp_sampler = TemperatureSampler()
    temp_sampler.start()

    try:
        # Calentamiento con inferencia real (no solo cap.read()): el primer
        # `model.track()` paga la inicialización del contexto CUDA, el
        # autotuning de cuDNN y la transferencia de pesos a la GPU -- en este
        # equipo, ese costo se midió en hasta ~8.8 segundos sobre un solo
        # frame. Sin calentar con inferencia real, ese costo cae dentro del
        # primer frame medido y arruina media, std y hasta el orden esperado
        # entre modelos. `persist=True` acumula tracks entre llamadas, así
        # que el estado se reinicia después (ver reset_state() más abajo) para
        # que los vehículos "vistos" durante el calentamiento no ensucien el
        # conteo de IDs únicos ni las trayectorias de la ventana medida.
        print(f"  ⏳ Calentamiento ({warmup_frames} frames)...")
        warmed = 0
        for _ in range(warmup_frames):
            ret, frame = cap.read()
            if not ret:
                break
            tracker.update(frame, warmed)
            warmed += 1

        if warmed == 0:
            logger.warning(
                "No se pudo calentar el modelo %s+%s: el video no tiene frames suficientes. "
                "Las primeras mediciones incluirán el costo de inicialización.",
                model_cfg["id"], tracker_name,
            )

        tracker.reset_state()
        tracker.synchronize()

        system_metrics = SystemMetrics()
        system_metrics.start()

        # frame_idx continúa desde `warmed`, no reinicia en 0: así `t_video`
        # (frame_idx / source_fps, ver TimeBase) sigue anclado a la posición
        # real del video incluso con calentamiento consumiendo los primeros
        # frames del archivo.
        with tqdm(total=frames_to_process, desc=f"{model_cfg['id']} + {tracker_name}", unit="frame") as progress:
            frame_idx = warmed
            frames_measured = 0
            while frames_measured < frames_to_process:
                ret, frame = cap.read()
                if not ret:
                    break

                tracker.synchronize()  # no arrastrar trabajo pendiente del frame previo
                t0 = time.perf_counter()
                tracker.update(frame, frame_idx)
                tracker.synchronize()  # esperar a que la inferencia de este frame termine de verdad
                t1 = time.perf_counter()

                inference_times.append((t1 - t0) * 1000.0)
                system_samples.append(system_metrics.measure())
                frame_idx += 1
                frames_measured += 1
                progress.update(1)
    finally:
        cap.release()

    temp_c_max = temp_sampler.stop()
    measurement_conditions = {
        "temp_c_before": temp_c_before,
        "temp_c_after": read_cpu_temp_c(),
        "temp_c_max": temp_c_max,
        "throttled_before": throttled_before,
        "throttled_after": read_throttled(),
        "swap_used_mb_before": swap_used_mb_before,
        "swap_used_mb_after": read_swap_used_mb(),
        "platform": snapshot_platform_info(),
    }

    tracker.finalize()

    tracks_path = ""
    if save_tracks:
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        tracks_path = os.path.join(tracks_dir, f"{model_cfg['id']}_{tracker_name}_{video_name}.json")
        tracker.save_tracks(tracks_path)

    quality = TrackingQuality(tracker.tracks, (width, height), config).compute()

    inference_arr = np.array(inference_times) if inference_times else np.array([0.0])
    fps_arr = np.where(inference_arr > 0, 1000.0 / inference_arr, 0.0)
    ram_arr = np.array([s["ram_mb"] for s in system_samples]) if system_samples else np.array([0.0])
    cpu_arr = np.array([s["cpu_percent"] for s in system_samples]) if system_samples else np.array([0.0])
    inference_ms_median = float(np.median(inference_arr))

    row: Dict[str, Any] = {
        "model_id": model_cfg["id"],
        "tracker": tracker_name,
        "device": tracker.device,
        "imgsz": tracker.imgsz,
        "model_input_shape": tracker.model_input_shape,
        "frames_processed": len(inference_times),
        "fps_mean": float(fps_arr.mean()),
        "fps_std": float(fps_arr.std(ddof=0)),
        "fps_p5": float(np.percentile(fps_arr, 5)) if len(fps_arr) else 0.0,
        "fps_median": float(np.median(fps_arr)),
        "inference_ms_mean": float(inference_arr.mean()),
        "inference_ms_std": float(inference_arr.std(ddof=0)),
        "inference_ms_median": inference_ms_median,
        "inference_ms_p95": float(np.percentile(inference_arr, 95)),
        "inference_ms_trimmed_mean": _trimmed_mean(inference_arr),
        "outlier_frames": int(np.sum(inference_arr > 10 * inference_ms_median)) if inference_ms_median > 0 else 0,
        "ram_mb_mean": float(ram_arr.mean()),
        "cpu_percent_mean": float(cpu_arr.mean()),
        "roi_enabled": roi_filter is not None,
        "roi_area_ratio": roi_filter.area_ratio() if roi_filter is not None else None,
        "crop_inference": crop_rect is not None,
        "crop_rect": list(crop_rect) if crop_rect is not None else None,
        "crop_area_ratio": roi_filter.crop_inference_area_ratio() if crop_rect is not None else None,
        "tracks_path": tracks_path,
        "measurement_conditions": measurement_conditions,
    }
    row.update(quality)

    return row, tracker


def save_results(rows: List[dict], config: dict, video_path: str, timestamp: str, benchmarks_dir: str) -> Tuple[str, str]:
    """
    Guarda la tabla comparativa (CSV) y el resumen completo (JSON) del
    benchmark de seguimiento.

    Retorna:
        tuple[str, str]: (ruta del CSV, ruta del JSON).
    """
    csv_path = os.path.join(benchmarks_dir, f"tracking_comparison_{timestamp}.csv")
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    json_path = os.path.join(benchmarks_dir, f"tracking_summary_{timestamp}.json")
    payload = {
        "video_path": video_path,
        "timestamp": timestamp,
        "config": config,
        "results": rows,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print("\nArchivos generados:")
    print(f"  \U0001F4CA {csv_path}")
    print(f"  \U0001F4CB {json_path}")
    logger.info("Resultados de seguimiento guardados en %s y %s", csv_path, json_path)

    return csv_path, json_path


def generate_plots(rows: List[dict], plots_dir: str, timestamp: str) -> None:
    """
    Genera las tres gráficas comparativas del benchmark de seguimiento.

    Retorna:
        None
    """
    sns.set_theme(style="whitegrid")
    df = pd.DataFrame(rows)
    df["combination"] = df["model_id"] + "+" + df["tracker"]

    # 1. FPS por modelo, barras agrupadas por tracker.
    models = sorted(df["model_id"].unique())
    trackers = sorted(df["tracker"].unique())
    x = np.arange(len(models))
    bar_width = 0.8 / max(1, len(trackers))

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, tracker_name in enumerate(trackers):
        sub = df[df["tracker"] == tracker_name].set_index("model_id").reindex(models)
        ax.bar(x + i * bar_width, sub["fps_mean"], bar_width, yerr=sub["fps_std"],
               capsize=3, label=tracker_name)
    ax.set_xticks(x + bar_width * (len(trackers) - 1) / 2)
    ax.set_xticklabels(models, rotation=20)
    ax.axhline(15, color="red", linestyle="--", label="Mínimo embebido (15 FPS)")
    ax.set_title("FPS de seguimiento por modelo y tracker")
    ax.set_xlabel("Modelo")
    ax.set_ylabel("FPS")
    ax.legend()
    fig.tight_layout()
    fps_path = os.path.join(plots_dir, "tracking_fps_comparison.png")
    fig.savefig(fps_path, dpi=150)
    plt.close(fig)

    # 2. Calidad: inestabilidad de identidad y fragmentación por combinación.
    order = df.sort_values("identity_instability")["combination"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    sns.barplot(data=df, x="combination", y="identity_instability", order=order, ax=axes[0], color="indianred")
    axes[0].set_title("Inestabilidad de identidad (indicador indirecto, no MOTA/HOTA)")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("interior_births + interior_deaths / unique_ids")
    axes[0].tick_params(axis="x", rotation=45)
    sns.barplot(data=df, x="combination", y="fragment_ratio", order=order, ax=axes[1], color="steelblue")
    axes[1].set_title("Fracción de tracks fragmentados")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=45)
    fig.tight_layout()
    quality_path = os.path.join(plots_dir, "tracking_quality.png")
    fig.savefig(quality_path, dpi=150)
    plt.close(fig)

    # 3. Compromiso FPS vs. inestabilidad — la gráfica que justifica la
    #    elección final entre tracker/modelo.
    fig, ax = plt.subplots(figsize=(8, 6))
    palette = sns.color_palette("husl", len(df))
    for (_, row), color in zip(df.iterrows(), palette):
        ax.scatter(row["identity_instability"], row["fps_mean"], s=120, color=color)
        ax.annotate(
            row["combination"], (row["identity_instability"], row["fps_mean"]),
            textcoords="offset points", xytext=(6, 6), fontsize=9,
        )
    ax.set_title("Compromiso: FPS vs. inestabilidad de identidad (indicador indirecto)")
    ax.set_xlabel("Inestabilidad de identidad (más bajo = mejor)")
    ax.set_ylabel("FPS")
    fig.tight_layout()
    tradeoff_path = os.path.join(plots_dir, "tracking_tradeoff.png")
    fig.savefig(tradeoff_path, dpi=150)
    plt.close(fig)

    print(f"  \U0001F4C8 {fps_path}")
    print(f"  \U0001F4C8 {quality_path}")
    print(f"  \U0001F4C8 {tradeoff_path}")
    logger.info("Gráficas de seguimiento guardadas en %s", plots_dir)


def print_summary_table(rows: List[dict]) -> None:
    """
    Imprime la tabla resumen final en consola, ordenada por FPS descendente,
    marcando el mejor FPS y el mejor compromiso FPS/estabilidad.

    Retorna:
        None
    """
    df = pd.DataFrame(rows).sort_values("fps_mean", ascending=False)
    best_fps_combo = f"{df.iloc[0]['model_id']}+{df.iloc[0]['tracker']}"

    median_instability = df["identity_instability"].median()
    candidates = df[df["identity_instability"] <= median_instability].sort_values("fps_mean", ascending=False)
    best_tradeoff_row = candidates.iloc[0] if not candidates.empty else df.iloc[0]
    best_tradeoff_combo = f"{best_tradeoff_row['model_id']}+{best_tradeoff_row['tracker']}"

    print("\n" + "═" * 20 + " RESULTADOS DE SEGUIMIENTO " + "═" * 20)
    print(f'{"Modelo+Tracker":<24}│ {"FPS":>7} │ {"IDs":>5} │ {"Frag.":>6} │ {"Inestab.":>8} │ {"Recta":>6}')
    print("─" * 24 + "┼" + "─" * 9 + "┼" + "─" * 7 + "┼" + "─" * 8 + "┼" + "─" * 10 + "┼" + "─" * 7)

    for _, r in df.iterrows():
        combo = f"{r['model_id']}+{r['tracker']}"
        marker = ("*" if combo == best_fps_combo else "") + ("+" if combo == best_tradeoff_combo else "")
        label = f"{combo}{marker}"
        print(
            f'{label:<24}│ {r["fps_mean"]:>7.1f} │ {int(r["unique_ids"]):>5} │ '
            f'{r["fragment_ratio"]:>6.2f} │ {r["identity_instability"]:>8.2f} │ {r["straightness_mean"]:>6.2f}'
        )

    print("─" * 68)
    print("*  Mejor FPS    +  Mejor compromiso FPS/estabilidad "
          "(mayor FPS entre los de inestabilidad <= mediana)")
    print("\nRecordatorio: 'Inestab.' es un indicador indirecto (ver src/tracking/quality.py), no MOTA/HOTA.")


def main() -> None:
    """
    Punto de entrada principal: resuelve la matriz modelo x tracker, pide
    confirmación, corre cada combinación y genera los resultados comparativos.

    Retorna:
        None
    """
    args = parse_args()
    config = load_config(args.config)

    setup_tracking_logging(config["paths"]["results"])
    config = apply_overrides(config, args)

    video_path = args.video or find_video(config["paths"]["videos"])
    if video_path is None:
        print(f"✗ No se especificó --video y no se encontró ningún .mp4 en "
              f"{config['paths']['videos']}")
        sys.exit(1)
    if not os.path.isfile(video_path):
        print(f"✗ El video especificado no existe: {video_path}")
        sys.exit(1)

    tracking_cfg = config.setdefault("tracking", {})
    tracker_config_dir = tracking_cfg.get("tracker_config_dir", "config/trackers/")
    tracks_dir = tracking_cfg.get("tracks_dir", "results/tracks/")
    os.makedirs(tracks_dir, exist_ok=True)

    models = resolve_models(config, args.models)
    trackers = resolve_trackers(args.trackers, tracker_config_dir)

    total_frames, source_fps, width, height = peek_video_info(video_path)
    if args.fps is not None:
        source_fps = args.fps
    if source_fps <= 0:
        print(f"✗ El video no reporta FPS válidos ({source_fps}). Pasalos manualmente con --fps.")
        sys.exit(1)

    frames_to_process = min(total_frames, args.max_frames) if args.max_frames else total_frames
    if frames_to_process <= 0:
        print("✗ El video no tiene frames para procesar.")
        sys.exit(1)

    print_banner(video_path, models, trackers, frames_to_process, source_fps)

    answer = input("\n¿Continuar? [S/n]: ").strip().lower()
    if answer not in ("", "s", "si", "sí", "y", "yes"):
        print("Benchmark de seguimiento cancelado por el usuario.")
        sys.exit(0)

    benchmarks_dir = config["paths"].get("benchmarks", "results/benchmarks/")
    plots_dir = config["paths"].get("plots", "results/plots/")
    os.makedirs(benchmarks_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    device = config.get("benchmark", {}).get("device", "cpu")

    roi_cfg = config.get("roi", {})
    roi_filter = None
    if roi_cfg.get("enabled"):
        roi_path = roi_cfg.get("file", "config/roi.json")
        try:
            roi_data = load_roi(roi_path)
        except (FileNotFoundError, ValueError) as exc:
            print(f"✗ Error cargando la ROI: {exc}")
            sys.exit(1)
        roi_filter = ROIFilter(roi_data, (width, height), config)
        print(f"\nROI activa para este benchmark de seguimiento ({roi_filter.area_ratio() * 100:.1f}% del frame)")

    if roi_cfg.get("crop_inference"):
        if roi_filter is None:
            print(
                "✗ roi.crop_inference requiere una ROI activa (roi.enabled: true, o pasá "
                "--roi / --roi-file / --crop-roi): sin polígono no hay alrededor de qué recortar."
            )
            sys.exit(1)
        print(
            f"Seguimiento sobre el recorte de la ROI: {roi_filter.crop_inference_rect()} "
            f"({roi_filter.crop_inference_area_ratio() * 100:.1f}% del frame)"
        )

    crop_inference = bool(roi_cfg.get("crop_inference"))
    crop_desc = "con recorte de ROI" if crop_inference else "sin recorte de ROI"
    baseline_candidates = load_detection_summaries(benchmarks_dir)
    print(
        f"\n{len(baseline_candidates)} resumen(es) de detección pura en {benchmarks_dir} como candidatos a "
        f"baseline de overhead. Por combinación se usa el más reciente con el MISMO modelo, dispositivo "
        f"(device='{device}'), recorte ({crop_desc}) y número de cuadros medidos; si no hay ninguno, el "
        f"overhead queda en null."
    )

    logger.info("Iniciando benchmark de seguimiento sobre %s", video_path)

    rows: List[Dict[str, Any]] = []
    total = len(models) * len(trackers)
    idx = 0

    for model_cfg in models:
        for tracker_name in trackers:
            idx += 1
            print(f"\n[{idx}/{total}] Evaluando {model_cfg['id']} + {tracker_name}...")
            logger.info("[%d/%d] Evaluando %s + %s", idx, total, model_cfg["id"], tracker_name)

            try:
                row, _tracker = run_one_combination(
                    model_cfg, tracker_name, config, video_path, frames_to_process,
                    source_fps, width, height, tracks_dir, not args.no_save_tracks, roi_filter,
                )
            except Exception as exc:
                logger.error("Error evaluando %s + %s: %s", model_cfg["id"], tracker_name, exc, exc_info=True)
                print(f"  ✗ Error evaluando {model_cfg['id']} + {tracker_name}: {exc}")
                continue

            baseline, baseline_path, baseline_data, closest = find_comparable_baseline(
                baseline_candidates, model_cfg["id"], device, crop_inference, row["frames_processed"],
            )
            if baseline is not None and baseline.get("inference_ms_mean"):
                row["detection_only_fps_mean"] = baseline["fps_mean"]
                row["detection_only_inference_ms_mean"] = baseline["inference_ms_mean"]
                row["tracking_overhead_ms"] = row["inference_ms_mean"] - baseline["inference_ms_mean"]
                row["tracking_overhead_pct"] = (
                    100.0 * row["tracking_overhead_ms"] / baseline["inference_ms_mean"]
                )
                row["detection_baseline_path"] = baseline_path
                row["detection_baseline_device"] = device
                row["detection_baseline_crop_inference"] = baseline["crop_inference"]
                row["detection_baseline_frames_processed"] = baseline["frames_processed"]
                print(
                    f"  Overhead de seguimiento calculado contra {os.path.basename(baseline_path)} "
                    f"(device={device}, {crop_desc}, {baseline['frames_processed']} cuadros medidos)."
                )

                # Condiciones que NO descartan el baseline pero lo vuelven menos estricto: se avisa.
                baseline_roi_enabled = bool(baseline_data.get("roi", {}).get("enabled", False))
                if baseline_roi_enabled != bool(row["roi_enabled"]):
                    print(
                        f"  ⚠ El baseline de detección tiene ROI "
                        f"{'activa' if baseline_roi_enabled else 'inactiva'}, pero esta corrida de seguimiento "
                        f"tiene ROI {'activa' if row['roi_enabled'] else 'inactiva'}. El overhead no es "
                        f"estrictamente comparable."
                    )
                baseline_video = os.path.basename(str(baseline_data.get("video_path", "")))
                if baseline_video and baseline_video != os.path.basename(video_path):
                    print(
                        f"  ⚠ El baseline de detección se midió sobre '{baseline_video}', pero esta corrida "
                        f"de seguimiento usó '{os.path.basename(video_path)}'. El overhead no es "
                        f"estrictamente comparable."
                    )
            else:
                row["detection_only_fps_mean"] = None
                row["detection_only_inference_ms_mean"] = None
                row["tracking_overhead_ms"] = None
                row["tracking_overhead_pct"] = None
                row["detection_baseline_path"] = None
                row["detection_baseline_device"] = None
                row["detection_baseline_crop_inference"] = None
                row["detection_baseline_frames_processed"] = None
                mode_flag = " --crop-roi" if crop_inference else (" --roi" if row["roi_enabled"] else "")
                seen = f" El más reciente con ese modelo fue: {closest}." if closest else ""
                print(
                    f"  ⚠ Sin baseline de detección comparable para {model_cfg['id']} (device='{device}', "
                    f"{crop_desc}, {row['frames_processed']} cuadros medidos): overhead en null.{seen} "
                    f"Para obtenerlo: python scripts/run_benchmark.py --video {video_path} "
                    f"--models {model_cfg['id']} --device {device}{mode_flag} --max-frames {row['frames_processed']}"
                )

            rows.append(row)
            print(
                f"  ✓ {model_cfg['id']}+{tracker_name} completado: "
                f"{row['fps_mean']:.1f} FPS | {row['unique_ids']} IDs | "
                f"inestabilidad {row['identity_instability']:.2f}"
            )

    if not rows:
        print("\n✗ Ninguna combinación pudo evaluarse correctamente. No se generaron resultados.")
        sys.exit(1)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_results(rows, config, video_path, timestamp, benchmarks_dir)
    generate_plots(rows, plots_dir, timestamp)
    print_summary_table(rows)


if __name__ == "__main__":
    main()
