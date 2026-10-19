#!/usr/bin/env python3
"""
Prueba de las reglas del overhead de seguimiento y de la selección de su
baseline de detección:

  1. `check_tracking_overhead_floor` (bloqueante) solo falla por debajo de
     -1.0 ms; `check_tracking_overhead_positive` (advertencia) cubre de -1.0
     a 0 ms.
  2. `check_baseline_coherence` exige mismo dispositivo, mismo estado de
     recorte de ROI y mismo número de cuadros medidos.
  3. `find_comparable_baseline` elige el más reciente que cumpla esas
     condiciones (más el mismo modelo), y si no hay ninguno dice qué había.
  4. `load_detection_summaries` ordena del más reciente al más viejo y omite
     los archivos corruptos.

Los resúmenes son sintéticos (no hace falta ninguna corrida real).

Script standalone (no pytest, no hay tests/ en este proyecto): imprime ✓/✗
por caso y sale con código de error si algo falla.

Uso:
    python scripts/test_tracking_baseline.py
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.run_tracking_benchmark import find_comparable_baseline, load_detection_summaries  # noqa: E402
from scripts.verify_benchmark_fix import (  # noqa: E402
    check_baseline_coherence, check_tracking_overhead_floor, check_tracking_overhead_positive,
)


class _Case:
    """Acumula resultados e imprime ✓/✗ por caso."""

    def __init__(self) -> None:
        self.all_passed = True

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        self.all_passed = self.all_passed and ok
        print(f"  [{'✓' if ok else '✗'}] {name}" + (f": {detail}" if detail else ""))


def _row(overhead, **extra):
    row = {"model_id": "yolov8s", "tracker": "bytetrack", "tracking_overhead_ms": overhead}
    row.update(extra)
    return row


def _summary(model_id="yolov8s", device="cuda", crop=None, frames=900, video="trafico_03.mp4", roi=True, tag=""):
    """Resumen de detección pura sintético. crop=None emula uno anterior a `crop_inference` (sin la clave)."""
    model = {"model_id": model_id, "device": device, "frames_processed": frames,
             "fps_mean": 70.0, "inference_ms_mean": 14.0, "tag": tag}
    if crop is not None:
        model["crop_inference"] = crop
    return {"video_path": f"data/videos/{video}", "roi": {"enabled": roi}, "models": [model]}


def main() -> None:
    t = _Case()

    # --- 1. Regla del overhead: bloqueante bajo -1.0, advertencia entre -1.0 y 0. ---
    cases = [  # (overhead, falla el piso (bloqueante), avisa el signo (advertencia))
        (-1.5, True, False),    # por debajo del ruido: baseline mal elegido -> bloquea; el piso ya lo cubre
        (-1.0, False, True),    # justo en el borde: "solo si < -1.0" bloquea, así que acá solo avisa
        (-0.5, False, True),
        (0.0, False, True),
        (0.3, False, False),    # positivo: sin objeciones
        (None, False, False),   # sin baseline: no se evalúa
    ]
    for overhead, expect_floor_fail, expect_warn in cases:
        floor_ok, _ = check_tracking_overhead_floor([_row(overhead)])
        pos_ok, _ = check_tracking_overhead_positive([_row(overhead)])
        t.check(
            f"overhead={overhead}: bloqueante={'falla' if not floor_ok else 'pasa'}, advertencia={'avisa' if not pos_ok else 'calla'}",
            (not floor_ok) == expect_floor_fail and (not pos_ok) == expect_warn,
        )

    # --- 2. Coherencia del baseline: dispositivo, recorte y cuadros medidos. ---
    base = dict(
        device="cuda", detection_baseline_device="cuda",
        crop_inference=False, detection_baseline_crop_inference=False,
        frames_processed=900, detection_baseline_frames_processed=900,
    )
    t.check("coherencia: todo coincide -> pasa", check_baseline_coherence([_row(0.3, **base)])[0])
    t.check(
        "coherencia: dispositivo distinto -> falla",
        not check_baseline_coherence([_row(0.3, **{**base, "detection_baseline_device": "cpu"})])[0],
    )
    t.check(
        "coherencia: recorte distinto -> falla",
        not check_baseline_coherence([_row(0.3, **{**base, "crop_inference": True})])[0],
    )
    t.check(
        "coherencia: cuadros medidos distintos -> falla",
        not check_baseline_coherence([_row(0.3, **{**base, "detection_baseline_frames_processed": 300})])[0],
    )
    t.check("coherencia: sin overhead (sin baseline) -> no se evalúa", check_baseline_coherence([_row(None, device="cuda")])[0])
    t.check(
        "coherencia: resumen anterior sin los campos nuevos -> no se evalúa lo que falta",
        check_baseline_coherence([_row(0.3, device="cuda", detection_baseline_device="cuda")])[0],
    )

    # --- 3. Selección del baseline (candidatos del más reciente al más viejo). ---
    candidates = [
        ("a_cuda_900_nuevo.json", _summary(device="cuda", crop=False, frames=900, tag="a")),
        ("b_cpu_900.json", _summary(device="cpu", crop=False, frames=900, tag="b")),
        ("c_cuda_crop_900.json", _summary(device="cuda", crop=True, frames=900, tag="c")),
        ("d_cuda_300.json", _summary(device="cuda", crop=False, frames=300, tag="d")),
        ("e_cuda_900_viejo.json", _summary(device="cuda", crop=False, frames=900, tag="e")),
        ("f_otro_modelo.json", _summary(model_id="yolov8n", device="cuda", crop=False, frames=900, tag="f")),
        ("g_sin_clave_crop.json", _summary(model_id="yolov11x", device="cuda", crop=None, frames=900, tag="g")),
    ]

    stats, path, _, _ = find_comparable_baseline(candidates, "yolov8s", "cuda", False, 900)
    t.check("baseline: elige el MÁS RECIENTE que cumple todo", path == "a_cuda_900_nuevo.json", f"ruta={path}")

    stats, path, _, closest = find_comparable_baseline(candidates, "yolov8s", "cuda", True, 900)
    t.check("baseline: con recorte solo acepta uno con recorte", path == "c_cuda_crop_900.json", f"ruta={path}")

    stats, path, _, closest = find_comparable_baseline(candidates, "yolov8s", "cuda", False, 899)
    t.check(
        "baseline: distinto número de cuadros medidos -> ninguno, y dice qué había",
        stats is None and path is None and closest is not None and "900 cuadros" in closest,
        f"más reciente de ese modelo: {closest}",
    )

    stats, path, _, closest = find_comparable_baseline(candidates, "yolov8s", "cpu", False, 300)
    t.check("baseline: ni dispositivo ni cuadros coinciden -> ninguno", stats is None and closest is not None)

    stats, path, _, closest = find_comparable_baseline(candidates, "yolov8m", "cuda", False, 900)
    t.check("baseline: modelo que no aparece -> ninguno, sin descripción", stats is None and closest is None)

    stats, path, _, _ = find_comparable_baseline(candidates, "yolov11x", "cuda", False, 900)
    t.check("baseline: un resumen sin la clave crop_inference cuenta como SIN recorte", path == "g_sin_clave_crop.json")
    stats, path, _, _ = find_comparable_baseline(candidates, "yolov11x", "cuda", True, 900)
    t.check("baseline: ...y no sirve de baseline para una corrida CON recorte", path is None)

    # --- 4. Carga de resúmenes: orden y archivos corruptos. ---
    with tempfile.TemporaryDirectory() as tmp:
        for name, content in (
            ("summary_20260101_000000.json", json.dumps(_summary(tag="viejo"))),
            ("summary_20260102_000000.json", "{esto no es json"),
            ("summary_20260103_000000.json", json.dumps(_summary(tag="nuevo"))),
            ("tracking_summary_20260104_000000.json", json.dumps({"results": []})),  # no es de detección
        ):
            with open(os.path.join(tmp, name), "w", encoding="utf-8") as f:
                f.write(content)
        loaded = load_detection_summaries(tmp)
        tags = [data["models"][0]["tag"] for _, data in loaded]
        t.check(
            "carga: del más reciente al más viejo, sin corruptos ni resúmenes de seguimiento",
            tags == ["nuevo", "viejo"], f"tags={tags}",
        )

    if t.all_passed:
        print("\n✓ Las reglas del overhead y la selección del baseline se comportan como se espera.")
    else:
        print("\n✗ Algún caso no se comportó como se esperaba — revisar arriba.")
        sys.exit(1)


if __name__ == "__main__":
    main()
