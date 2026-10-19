#!/usr/bin/env python3
"""
Verifica que la corrección del banco de detección y del banco de seguimiento
(calentamiento real, sincronización CUDA, estadísticas robustas a atípicos,
baseline de overhead del mismo dispositivo) se comporten como se espera,
sobre un `summary_*.json` (detección) o `tracking_summary_*.json`
(seguimiento) ya generado.

El tipo de resumen se detecta por sus claves (`"models"` = detección,
`"results"` = seguimiento), no por el nombre del archivo.

Uso:
    python scripts/verify_benchmark_fix.py
    python scripts/verify_benchmark_fix.py --summary results/benchmarks/summary_20261012_123456.json
    python scripts/verify_benchmark_fix.py --summary results/benchmarks/tracking_summary_20261012_123456.json
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_FAMILIES = [["yolov8n", "yolov8s", "yolov8m"], ["yolo11n", "yolo11s"]]


def parse_args() -> argparse.Namespace:
    """Define y parsea los argumentos de línea de comandos del script."""
    parser = argparse.ArgumentParser(
        description="Verifica la corrección del benchmark de detección y/o de seguimiento."
    )
    parser.add_argument(
        "--summary", type=str, default=None,
        help="Ruta a un summary_*.json o tracking_summary_*.json concreto.",
    )
    parser.add_argument(
        "--benchmarks-dir", type=str, default="results/benchmarks/",
        help="Directorio donde buscar el summary más reciente (de cualquiera de los dos "
             "tipos) si no se pasa --summary.",
    )
    return parser.parse_args()


def find_latest_summary(benchmarks_dir: str):
    """
    Busca el resumen más reciente (por fecha de modificación) entre
    `summary_*.json` (detección) y `tracking_summary_*.json` (seguimiento).

    Retorna:
        str | None: ruta al más reciente de ambos tipos, o None si no hay
        ninguno.
    """
    candidates = (
        glob.glob(os.path.join(benchmarks_dir, "summary_*.json"))
        + glob.glob(os.path.join(benchmarks_dir, "tracking_summary_*.json"))
    )
    return max(candidates, key=os.path.getmtime) if candidates else None


def _row_label(r: dict) -> str:
    """
    Etiqueta legible de una fila para los mensajes de detalle: "model_id"
    para un resumen de detección, "model_id+tracker" para uno de
    seguimiento (donde el mismo model_id puede repetirse con trackers
    distintos, y dejaría mensajes ambiguos si se etiquetara solo por modelo).

    Retorna:
        str
    """
    model_id = r.get("model_id", "?")
    tracker = r.get("tracker")
    return f"{model_id}+{tracker}" if tracker else model_id


def check_fps_time_coherence(rows):
    """
    Comprobación: `abs(1000 / inference_ms_median - fps_median) < 1` para
    cada fila. Si falla, las dos métricas siguen midiendo cosas distintas.
    Aplica igual a resúmenes de detección y de seguimiento.

    Retorna:
        tuple[bool, str]: (pasó, detalle).
    """
    problems = []
    for r in rows:
        median, fps_median = r.get("inference_ms_median"), r.get("fps_median")
        if median is None or fps_median is None:
            problems.append(f"{_row_label(r)}: faltan inference_ms_median/fps_median (¿se corrió con el código corregido?)")
            continue
        diff = abs(1000.0 / median - fps_median) if median > 0 else float("inf")
        if diff >= 1.0:
            problems.append(f"{_row_label(r)}: diferencia de {diff:.2f} FPS (esperado < 1)")
    passed = not problems
    return passed, ("todas las coherencias dentro de 1 FPS" if passed else "; ".join(problems))


def check_no_startup_outliers(rows):
    """
    Comprobación: `outlier_frames == 0` en todas las filas. Aplica igual a
    resúmenes de detección y de seguimiento.

    Retorna:
        tuple[bool, str]: (pasó, detalle).
    """
    problems = [
        f"{_row_label(r)}: {r.get('outlier_frames')} frame(s) atípico(s)"
        for r in rows if r.get("outlier_frames", 0) != 0
    ]
    passed = not problems
    return passed, ("sin atípicos de arranque en ninguna fila" if passed else "; ".join(problems))


def check_monotonic_order(rows):
    """
    Comprobación (solo detección, no bloqueante): dentro de cada familia, el
    modelo con más parámetros debería reportar `inference_ms_median` mayor o
    igual que el más chico (yolov8n ≤ yolov8s ≤ yolov8m; yolo11n ≤ yolo11s).
    Puede violarse por optimizaciones específicas de arquitectura, pero
    merece revisión manual.

    Retorna:
        tuple[bool, str]: (se respetó el orden, detalle).
    """
    by_id = {r["model_id"]: r for r in rows}
    violations = []
    for family in _FAMILIES:
        present = [mid for mid in family if mid in by_id]
        for smaller, bigger in zip(present, present[1:]):
            ms_smaller = by_id[smaller].get("inference_ms_median")
            ms_bigger = by_id[bigger].get("inference_ms_median")
            if ms_smaller is None or ms_bigger is None:
                continue
            if ms_smaller > ms_bigger:
                violations.append(f"{smaller} ({ms_smaller:.1f}ms) > {bigger} ({ms_bigger:.1f}ms)")
    passed = not violations
    return passed, ("orden monótono respetado en todas las familias" if passed else "; ".join(violations))


def check_bounded_std(rows):
    """
    Comprobación: `inference_ms_std` no debe superar 3× la mediana en
    ninguna fila. Bloqueante para detección, advertencia para seguimiento
    (ver tabla de comprobaciones en `main()`).

    Retorna:
        tuple[bool, str]: (pasó, detalle).
    """
    problems = []
    for r in rows:
        std, median = r.get("inference_ms_std"), r.get("inference_ms_median")
        if std is None or median is None or median <= 0:
            continue
        if std > 3 * median:
            problems.append(f"{_row_label(r)}: std={std:.1f}ms supera 3× la mediana ({3 * median:.1f}ms)")
    passed = not problems
    return passed, ("desviación acotada en todas las filas" if passed else "; ".join(problems))


# Un overhead de seguimiento ligeramente negativo es ruido de medición, no un baseline mal elegido: en
# GPU el overhead real es del orden de 0.2-0.5 ms y la variación entre corridas de la propia línea base
# es de ~1 ms, así que el signo solo no distingue "buen baseline con ruido" de "baseline equivocado".
# Por debajo de este umbral ya no cabe el ruido: es el baseline.
_OVERHEAD_FLOOR_MS = -1.0


def check_tracking_overhead_floor(rows):
    """
    Comprobación (solo seguimiento, **bloqueante**): si `tracking_overhead_ms`
    no es None, no puede ser menor que -1.0 ms. Agregar un seguidor nunca
    puede ser más rápido que solo detectar; un overhead por debajo de lo que
    el ruido de medición explica (~1 ms) delata un baseline de detección
    mal elegido (ver Defecto 2 de PROMPT_fix_tracking.md).

    Retorna:
        tuple[bool, str]: (pasó, detalle).
    """
    problems = []
    for r in rows:
        overhead = r.get("tracking_overhead_ms")
        if overhead is not None and overhead < _OVERHEAD_FLOOR_MS:
            problems.append(
                f"{_row_label(r)}: overhead={overhead:.2f}ms (menor que {_OVERHEAD_FLOOR_MS:.1f}ms: baseline mal elegido)"
            )
    passed = not problems
    return passed, (
        f"ningún overhead por debajo de {_OVERHEAD_FLOOR_MS:.1f}ms" if passed else "; ".join(problems)
    )


def check_tracking_overhead_positive(rows):
    """
    Comprobación (solo seguimiento, **advertencia**): un overhead entre
    -1.0 y 0 ms no se puede descartar como ruido de medición, pero tampoco
    es el resultado esperable (el seguimiento cuesta algo): conviene
    revisar que el baseline sea realmente comparable. No bloquea.

    Retorna:
        tuple[bool, str]: (sin advertencia, detalle).
    """
    warnings = []
    for r in rows:
        overhead = r.get("tracking_overhead_ms")
        if overhead is not None and _OVERHEAD_FLOOR_MS <= overhead <= 0:
            warnings.append(f"{_row_label(r)}: overhead={overhead:.2f}ms (dentro del ruido, pero no positivo)")
    passed = not warnings
    return passed, ("overhead positivo en todas las filas con baseline" if passed else "; ".join(warnings))


def check_baseline_coherence(rows):
    """
    Comprobación (solo seguimiento, bloqueante): donde haya overhead
    calculado, el baseline de detección debe coincidir con la corrida de
    seguimiento en **dispositivo**, **estado de recorte de ROI** y **número
    de cuadros medidos** — comparar tiempos medidos en condiciones distintas
    invalida el overhead. Los campos `detection_baseline_*` que falten
    (resúmenes anteriores a esta comprobación) no se evalúan.

    Retorna:
        tuple[bool, str]: (pasó, detalle).
    """
    problems = []
    for r in rows:
        if r.get("tracking_overhead_ms") is None:
            continue
        label = _row_label(r)

        baseline_device, run_device = r.get("detection_baseline_device"), r.get("device")
        if baseline_device is not None and run_device is not None and baseline_device != run_device:
            problems.append(f"{label}: baseline device='{baseline_device}' vs. corrida device='{run_device}'")

        baseline_crop, run_crop = r.get("detection_baseline_crop_inference"), r.get("crop_inference")
        if baseline_crop is not None and run_crop is not None and bool(baseline_crop) != bool(run_crop):
            problems.append(
                f"{label}: baseline {'con' if baseline_crop else 'sin'} recorte de ROI vs. corrida "
                f"{'con' if run_crop else 'sin'} recorte"
            )

        baseline_frames, run_frames = r.get("detection_baseline_frames_processed"), r.get("frames_processed")
        if baseline_frames is not None and run_frames is not None and baseline_frames != run_frames:
            problems.append(f"{label}: baseline con {baseline_frames} cuadros medidos vs. corrida con {run_frames}")

    passed = not problems
    return passed, (
        "baseline con el mismo dispositivo, recorte y número de cuadros en todos los casos"
        if passed else "; ".join(problems)
    )


def check_measurement_conditions(rows):
    """
    Comprobación (Parte 1.2, aplica a detección y a seguimiento): una fila es
    inválida si su `measurement_conditions` indica throttling térmico
    (`throttled_before`/`after` distinto de `"0x0"`), fuga a swap
    (`swap_used_mb_after - swap_used_mb_before > 50`), o un pico de
    temperatura `>= 80`°C. Una corrida de escritorio (todo en `None`, sin
    estos sensores) nunca falla por esta regla — `None` no es una condición
    anómala, es la ausencia del dato.

    Retorna:
        tuple[bool, str]: (pasó, detalle con cuál condición falló).
    """
    problems = []
    for r in rows:
        mc = r.get("measurement_conditions") or {}
        label = _row_label(r)

        for key in ("throttled_before", "throttled_after"):
            value = mc.get(key)
            if value is not None and value != "0x0":
                problems.append(f"{label}: {key}={value!r} (se esperaba \"0x0\")")

        swap_before, swap_after = mc.get("swap_used_mb_before"), mc.get("swap_used_mb_after")
        if swap_before is not None and swap_after is not None:
            delta = swap_after - swap_before
            if delta > 50:
                problems.append(f"{label}: swap subió {delta:.1f} MB durante la corrida (límite 50 MB)")

        temp_max = mc.get("temp_c_max")
        if temp_max is not None and temp_max >= 80:
            problems.append(f"{label}: temp_c_max={temp_max:.1f}°C (límite 80°C)")

    passed = not problems
    return passed, (
        "sin indicios de throttling, fuga a swap ni sobrecalentamiento" if passed else "; ".join(problems)
    )


_DETECTION_CHECKS = [
    ("1. Coherencia FPS-tiempo", check_fps_time_coherence, True),
    ("2. Ausencia de atípicos de arranque", check_no_startup_outliers, True),
    ("3. Orden monótono dentro de cada familia", check_monotonic_order, False),
    ("4. Desviación acotada", check_bounded_std, True),
    ("5. Condiciones de medición (térmico/swap)", check_measurement_conditions, True),
]

_TRACKING_CHECKS = [
    ("1. Coherencia FPS-tiempo", check_fps_time_coherence, True),
    ("2. Ausencia de atípicos de arranque", check_no_startup_outliers, True),
    ("3. Overhead de seguimiento no menor que -1.0 ms", check_tracking_overhead_floor, True),
    ("4. Overhead de seguimiento positivo", check_tracking_overhead_positive, False),
    ("5. Coherencia del baseline (dispositivo, recorte, cuadros)", check_baseline_coherence, True),
    ("6. Desviación acotada", check_bounded_std, False),
    ("7. Condiciones de medición (térmico/swap)", check_measurement_conditions, True),
]


def main() -> None:
    """Punto de entrada principal."""
    args = parse_args()
    summary_path = args.summary or find_latest_summary(args.benchmarks_dir)
    if not summary_path or not os.path.isfile(summary_path):
        print(
            f"✗ No se encontró ningún summary_*.json ni tracking_summary_*.json en "
            f"{args.benchmarks_dir}. Corré primero scripts/run_benchmark.py o "
            f"scripts/run_tracking_benchmark.py, o pasá --summary."
        )
        sys.exit(1)

    with open(summary_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "results" in data:
        kind, rows, checks = "seguimiento", data["results"], _TRACKING_CHECKS
    elif "models" in data:
        kind, rows, checks = "detección", data["models"], _DETECTION_CHECKS
    else:
        print(f"✗ {summary_path} no tiene ni 'models' ni 'results': no se reconoce el tipo de resumen.")
        sys.exit(1)

    if not rows:
        print(f"✗ {summary_path} no contiene filas para verificar.")
        sys.exit(1)

    print(f"Verificando ({kind}): {summary_path}\n")

    all_passed = True
    for name, check_fn, blocking in checks:
        passed, detail = check_fn(rows)
        if blocking:
            mark = "✓" if passed else "✗"
            all_passed = all_passed and passed
        else:
            mark = "✓" if passed else "⚠"
        print(f"  [{mark}] {name}: {detail}")

    if all_passed:
        print("\n✓ El benchmark corregido pasa todas las comprobaciones bloqueantes.")
    else:
        print("\n✗ Alguna comprobación bloqueante falló — revisá el detalle arriba antes de confiar en estos números.")
        sys.exit(1)


if __name__ == "__main__":
    main()
