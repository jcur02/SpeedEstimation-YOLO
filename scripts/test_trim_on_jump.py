#!/usr/bin/env python3
"""
Prueba de la Parte 2 (Defecto 8 — recorte del segmento perturbado):
`SpeedEstimator._filter_observations` debe, con `trim_on_jump: true`, partir
la trayectoria en cada salto imposible y conservar solo el segmento contiguo
más largo; con `false`, reproducir el comportamiento anterior (descarta solo
el punto de llegada del salto).

Trayectoria sintética sobre un plano identidad (1 px = 1 m, sin perspectiva),
así la velocidad real se controla directamente por el desplazamiento en
píxeles entre observaciones consecutivas — no depende de ninguna calibración
real ni de ningún archivo en disco.

Script standalone (no pytest, no hay tests/ en este proyecto): imprime ✓/✗
por caso y sale con código de error si algo falla.

Uso:
    python scripts/test_trim_on_jump.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.calibration.homography import CalibratedPlane
from src.speed.estimator import SpeedEstimator

_FPS = 30.0
_KMH_TO_MPS = 1.0 / 3.6


def _identity_plane():
    """Plano 1 px = 1 m, sin perspectiva: la velocidad real es el desplazamiento en píxeles."""
    return CalibratedPlane({
        "homography": np.eye(3).tolist(),
        "homography_inv": np.eye(3).tolist(),
        "frame_size": [1024, 576],
    })


def _base_config(trim_on_jump):
    """
    Config mínima y permisiva: relaja escala/zona/ventana para aislar el
    comportamiento de `_filter_observations` frente a saltos, sin que otros
    filtros (ajenos a esta prueba) rechacen la trayectoria por otro motivo.
    """
    return {
        "speed": {
            "window_s": 0.5,
            "min_window_points": 3,
            "smoothing_window_metric": 0,  # sin suavizar: la prueba necesita las posiciones exactas
            "skip_pixel_smoothing": True,
            "trim_on_jump": trim_on_jump,
            "filters": {
                "min_observations": 5,
                "min_distance_m": 1.0,
                "min_speed_kmh": 0.0,
                "max_plausible_kmh": 150.0,
                "max_scale_cm_per_px": 1.0e9,  # plano identidad da 100 cm/px; sin esto, todo se rechaza
                "hull_margin_m": 1.0e9,
                "min_r_squared": 0.0,
            },
        },
    }


def _make_track(segments, track_id=28, class_name="truck"):
    """
    Arma un track_dict sintético a partir de `segments`: lista de
    (velocidad_kmh, n_observaciones). Entre segmentos consecutivos inserta un
    salto de 3 m en un solo cuadro (una velocidad implícita de 324 km/h,
    bien por encima de max_plausible_kmh=150).

    Retorna:
        dict: track_dict con "track_id", "class_name" y "observations".
    """
    observations = []
    x = 0.0
    frame_idx = 0
    for seg_i, (speed_kmh, n) in enumerate(segments):
        step_m = speed_kmh * _KMH_TO_MPS / _FPS
        if seg_i > 0:
            x += 3.0  # el salto entre el último punto del segmento previo y este
        for _ in range(n):
            observations.append({
                "frame_idx": frame_idx, "t_video": frame_idx / _FPS,
                "ground_point": [x, 0.0],
            })
            x += step_m
            frame_idx += 1
    return {"track_id": track_id, "class_name": class_name, "observations": observations}


def main() -> None:
    all_passed = True

    # --- Caso 1: 20 obs a 12 km/h, salto de 3 m, 70 obs a 20 km/h (90 totales). ---
    # El segmento largo (70 obs, ~2.3 s) debe ganarle al corto (20 obs, ~0.63 s).
    track = _make_track([(12.0, 20), (20.0, 70)])
    assert len(track["observations"]) == 90, "la trayectoria sintética debe tener 90 observaciones"

    est_trim = SpeedEstimator(_base_config(trim_on_jump=True), plane=_identity_plane())
    result_trim = est_trim.estimate(track)

    ok = result_trim.is_valid
    ok = ok and abs(result_trim.speed_mean_kmh - 20.0) <= 0.3
    ok = ok and "segmento_recortado:20" in result_trim.quality_flags
    all_passed = all_passed and ok
    print(
        f"  [{'✓' if ok else '✗'}] trim_on_jump=true, salto temprano: "
        f"válido={result_trim.is_valid}, media={result_trim.speed_mean_kmh:.2f} km/h "
        f"(esperado 20 ± 0.3), flags={result_trim.quality_flags}"
    )

    est_notrim = SpeedEstimator(_base_config(trim_on_jump=False), plane=_identity_plane())
    result_notrim = est_notrim.estimate(track)

    # "Reproducir el valor actual": sin recorte, el segmento corrupto previo al salto
    # queda mezclado en el ajuste, así que la media no debe acercarse a 20 km/h de la
    # misma forma, y no debe aparecer la bandera de recorte (ese código ni se ejecuta).
    ok = result_notrim.is_valid
    ok = ok and "segmento_recortado" not in " ".join(result_notrim.quality_flags)
    ok = ok and abs(result_notrim.speed_mean_kmh - 20.0) > 0.3
    all_passed = all_passed and ok
    print(
        f"  [{'✓' if ok else '✗'}] trim_on_jump=false, salto temprano: "
        f"válido={result_notrim.is_valid}, media={result_notrim.speed_mean_kmh:.2f} km/h "
        f"(se espera sesgada, distinta del caso recortado), flags={result_notrim.quality_flags}"
    )

    # --- Caso 2: salto en la observación 80 de 90 (segmento largo ANTES del salto). ---
    # 80 obs a 20 km/h, salto de 3 m, 10 obs a 12 km/h. Debe conservarse el primero.
    track2 = _make_track([(20.0, 80), (12.0, 10)])
    assert len(track2["observations"]) == 90

    est_trim2 = SpeedEstimator(_base_config(trim_on_jump=True), plane=_identity_plane())
    result_trim2 = est_trim2.estimate(track2)

    ok = result_trim2.is_valid
    ok = ok and abs(result_trim2.speed_mean_kmh - 20.0) <= 0.3
    ok = ok and "segmento_recortado:10" in result_trim2.quality_flags
    all_passed = all_passed and ok
    print(
        f"  [{'✓' if ok else '✗'}] trim_on_jump=true, salto tardío (obs. 80/90): "
        f"válido={result_trim2.is_valid}, media={result_trim2.speed_mean_kmh:.2f} km/h "
        f"(esperado 20 ± 0.3, el segmento largo es el de ANTES del salto), flags={result_trim2.quality_flags}"
    )

    if all_passed:
        print("\n✓ Defecto 8 (recorte del segmento perturbado) se comporta como se espera.")
    else:
        print("\n✗ Algún caso no se comportó como se esperaba — revisar arriba.")
        sys.exit(1)


if __name__ == "__main__":
    main()
