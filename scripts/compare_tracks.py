#!/usr/bin/env python3
"""
Compara dos archivos de tracks (`results/tracks/*.json`) del MISMO video, para
responder "¿esta configuración ve lo mismo que la de referencia?" —por
ejemplo un modelo exportado contra su `.pt`, o inferir sobre el recorte de la
ROI contra el cuadro completo.

Mide, en este orden:
  1. **Cajas**: en cada cuadro presente en ambos archivos, el IoU de cada caja
     del candidato contra su mejor caja de la referencia. Si las cajas
     estuvieran desplazadas (p. ej. un recorte sin trasladar de vuelta al
     cuadro completo) el IoU caería a ~0; si el modelo ve lo mismo, ronda 1.
  2. **Tracks**: cuántos tiene cada uno, y qué track del candidato corresponde
     a cuál de la referencia (el que más cuadros comparte con IoU >= 0.5).
  3. **Velocidades** (con `--speeds`): las que da el estimador del proyecto
     sobre cada archivo —tracks válidos, media/mediana/rango— y la diferencia
     por vehículo entre tracks emparejados.

Uso:
    python scripts/compare_tracks.py REFERENCIA.json CANDIDATO.json
    python scripts/compare_tracks.py REFERENCIA.json CANDIDATO.json --speeds
"""
import argparse
import json
import os
import sys
from typing import Any, Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import yaml

_MATCH_IOU = 0.5


def parse_args() -> argparse.Namespace:
    """Define y parsea los argumentos de línea de comandos del script."""
    parser = argparse.ArgumentParser(description="Compara dos archivos de tracks del mismo video.")
    parser.add_argument("reference", help="Tracks de referencia (p. ej. el .pt sin recorte).")
    parser.add_argument("candidate", help="Tracks a evaluar (p. ej. el export NCNN, o con recorte de ROI).")
    parser.add_argument("--speeds", action="store_true", help="Compara también las velocidades del estimador.")
    parser.add_argument("--config", default="config/config.yaml", help="Config (para --speeds).")
    parser.add_argument("--calibration", default=None, help="calibration.json (para --speeds). Default: el del config.")
    return parser.parse_args()


def load_tracks(path: str) -> Dict[str, Any]:
    """Carga un JSON de tracks (ver `VehicleTracker.save_tracks`)."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def box_iou(a: List[float], b: List[float]) -> float:
    """IoU de dos cajas `[x1, y1, x2, y2]`."""
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def boxes_by_frame(data: Dict[str, Any]) -> Dict[int, List[Tuple[int, List[float]]]]:
    """`{frame_idx: [(track_id, bbox), ...]}` de todas las observaciones."""
    out: Dict[int, List[Tuple[int, List[float]]]] = {}
    for track in data["tracks"]:
        for obs in track["observations"]:
            out.setdefault(obs["frame_idx"], []).append((track["track_id"], obs["bbox"]))
    return out


def compare_boxes(ref: Dict[int, list], cand: Dict[int, list]) -> Dict[str, Any]:
    """
    IoU de cada caja del candidato contra su mejor caja de la referencia, en
    los cuadros presentes en ambos.

    Retorna:
        dict: `shared_frames`, `only_ref`, `only_cand` (cuadros con detección
        en uno solo), `ious` (np.ndarray) y `center_dx`/`center_dy` (desplazamiento
        medio del centro de las cajas con IoU >= 0.5, candidato - referencia).
    """
    shared = sorted(set(ref) & set(cand))
    ious, dxs, dys = [], [], []
    for frame in shared:
        for _, cbox in cand[frame]:
            best_iou, best_box = max(((box_iou(rbox, cbox), rbox) for _, rbox in ref[frame]), key=lambda x: x[0])
            ious.append(best_iou)
            if best_iou >= _MATCH_IOU:
                dxs.append(((cbox[0] + cbox[2]) - (best_box[0] + best_box[2])) / 2.0)
                dys.append(((cbox[1] + cbox[3]) - (best_box[1] + best_box[3])) / 2.0)
    return {
        "shared_frames": len(shared), "only_ref": len(set(ref) - set(cand)), "only_cand": len(set(cand) - set(ref)),
        "ious": np.array(ious), "center_dx": float(np.mean(dxs)) if dxs else float("nan"),
        "center_dy": float(np.mean(dys)) if dys else float("nan"),
    }


def match_tracks(ref_data: Dict[str, Any], cand_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Empareja cada track del candidato con el de la referencia con el que más
    cuadros comparte (con IoU >= 0.5 en ese cuadro).

    Retorna:
        list[dict]: por track del candidato, `cand_id`, `ref_id` (None si no
        comparte ningún cuadro), `shared_frames` y `median_iou`.
    """
    ref_obs = {t["track_id"]: {o["frame_idx"]: o["bbox"] for o in t["observations"]} for t in ref_data["tracks"]}
    pairs = []
    for track in cand_data["tracks"]:
        best_id, best_n, best_ious = None, 0, []
        for ref_id, frames in ref_obs.items():
            ious = [box_iou(frames[o["frame_idx"]], o["bbox"]) for o in track["observations"] if o["frame_idx"] in frames]
            ious = [v for v in ious if v >= _MATCH_IOU]
            if len(ious) > best_n:
                best_id, best_n, best_ious = ref_id, len(ious), ious
        pairs.append({
            "cand_id": track["track_id"], "ref_id": best_id, "shared_frames": best_n,
            "median_iou": float(np.median(best_ious)) if best_ious else float("nan"),
            "cand_frames": len(track["observations"]),
        })
    return pairs


def speed_results(tracks_path: str, config: dict, calibration_path: str) -> Dict[int, Any]:
    """Velocidades por track según `SpeedEstimator` (el mismo que usa `estimate_speed.py`)."""
    from src.calibration.homography import CalibratedPlane
    from src.speed.estimator import SpeedEstimator

    plane = CalibratedPlane.load(calibration_path)
    results = SpeedEstimator(config, plane=plane).estimate_all(tracks_path, estimator="window")
    return {r.track_id: r for r in results}


def _speed_line(label: str, results: Dict[int, Any]) -> str:
    valid = [r for r in results.values() if r.is_valid]
    if not valid:
        return f"  {label:10s} tracks={len(results)}  válidos=0"
    means = sorted(r.speed_mean_kmh for r in valid)
    return (f"  {label:10s} tracks={len(results)}  válidos={len(valid)}  media={np.mean(means):.1f}  "
            f"mediana={np.median(means):.1f}  rango={means[0]:.1f}-{means[-1]:.1f} km/h")


def main() -> None:
    """Punto de entrada principal."""
    args = parse_args()
    ref_data, cand_data = load_tracks(args.reference), load_tracks(args.candidate)

    print(f"Referencia: {args.reference}")
    print(f"Candidato:  {args.candidate}")
    for key in ("source_video", "frame_size", "total_frames_processed"):
        if ref_data.get(key) != cand_data.get(key):
            print(f"  ⚠ '{key}' difiere: referencia={ref_data.get(key)!r} vs. candidato={cand_data.get(key)!r}")

    print("\n== Cajas (cuadro a cuadro) ==")
    stats = compare_boxes(boxes_by_frame(ref_data), boxes_by_frame(cand_data))
    ious = stats["ious"]
    if len(ious):
        print(f"  cuadros con detección en ambos: {stats['shared_frames']}  "
              f"(solo referencia: {stats['only_ref']}, solo candidato: {stats['only_cand']})")
        print(f"  IoU: mediana={np.median(ious):.3f}  p10={np.percentile(ious, 10):.3f}  "
              f"cajas con IoU>={_MATCH_IOU}: {100 * np.mean(ious >= _MATCH_IOU):.1f}%  (n={len(ious)})")
        print(f"  desplazamiento medio del centro (candidato - referencia): "
              f"dx={stats['center_dx']:+.2f}px  dy={stats['center_dy']:+.2f}px")
    else:
        print("  no hay cuadros con detección en ambos archivos.")

    print("\n== Tracks ==")
    print(f"  referencia: {len(ref_data['tracks'])} tracks   candidato: {len(cand_data['tracks'])} tracks")
    pairs = match_tracks(ref_data, cand_data)
    unmatched = [p for p in pairs if p["ref_id"] is None]
    for p in pairs:
        who = f"ref {p['ref_id']:>3}" if p["ref_id"] is not None else "sin par"
        iou = f"IoU med {p['median_iou']:.3f}" if p["ref_id"] is not None else ""
        print(f"  cand {p['cand_id']:>3} ({p['cand_frames']:>4} cuadros) <-> {who}  "
              f"comparten {p['shared_frames']:>4}  {iou}")
    used_refs = {p["ref_id"] for p in pairs if p["ref_id"] is not None}
    missing = [t["track_id"] for t in ref_data["tracks"] if t["track_id"] not in used_refs]
    print(f"  tracks del candidato sin par en la referencia: {len(unmatched)}   "
          f"tracks de la referencia sin par en el candidato: {len(missing)}")

    if args.speeds:
        with open(args.config, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        calibration = args.calibration or config.get("calibration", {}).get("file", "config/calibration.json")
        ref_speeds = speed_results(args.reference, config, calibration)
        cand_speeds = speed_results(args.candidate, config, calibration)
        print("\n== Velocidades (estimador del proyecto, calibración " + os.path.basename(calibration) + ") ==")
        print(_speed_line("referencia", ref_speeds))
        print(_speed_line("candidato", cand_speeds))
        deltas = []
        for p in pairs:
            r, c = ref_speeds.get(p["ref_id"]), cand_speeds.get(p["cand_id"])
            if r is not None and c is not None and r.is_valid and c.is_valid:
                deltas.append(c.speed_mean_kmh - r.speed_mean_kmh)
                print(f"  cand {p['cand_id']:>3} <-> ref {p['ref_id']:>3}: "
                      f"{c.speed_mean_kmh:6.2f} vs {r.speed_mean_kmh:6.2f} km/h  (Δ {deltas[-1]:+.2f})")
        if deltas:
            print(f"  diferencia por vehículo: media={np.mean(deltas):+.2f}  máx |Δ|={np.max(np.abs(deltas)):.2f} km/h "
                  f"(n={len(deltas)})")


if __name__ == "__main__":
    main()
