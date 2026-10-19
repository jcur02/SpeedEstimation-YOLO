#!/usr/bin/env python3
"""
Prueba de la Parte 1 (instrumentación embebida): `check_measurement_conditions`
de `scripts/verify_benchmark_fix.py` debe marcar como inválida una fila con
throttling térmico o con fuga a swap, pero nunca una corrida de escritorio
donde todo viene en `None`.

Script standalone (no pytest, no hay tests/ en este proyecto): imprime ✓/✗
por caso y sale con código de error si algo falla.

Uso:
    python scripts/test_measurement_conditions.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.verify_benchmark_fix import check_measurement_conditions  # noqa: E402


def _row(model_id="yolov8n", **measurement_conditions):
    """Fila mínima con un bloque measurement_conditions dado."""
    return {"model_id": model_id, "measurement_conditions": measurement_conditions}


def _base_conditions(**overrides):
    """measurement_conditions con todas las claves en None, salvo las pasadas en overrides."""
    conditions = {
        "temp_c_before": None, "temp_c_after": None, "temp_c_max": None,
        "throttled_before": None, "throttled_after": None,
        "swap_used_mb_before": None, "swap_used_mb_after": None,
    }
    conditions.update(overrides)
    return conditions


def main() -> None:
    cases = [
        (
            "throttled \"0x50005\" -> inválido",
            [_row(**_base_conditions(throttled_after="0x50005"))],
            False,
        ),
        (
            "swap +200 MB -> inválido",
            [_row(**_base_conditions(swap_used_mb_before=100.0, swap_used_mb_after=300.0))],
            False,
        ),
        (
            "temp_c_max=85 -> inválido",
            [_row(**_base_conditions(temp_c_max=85.0))],
            False,
        ),
        (
            "todo None (corrida de escritorio) -> válido",
            [_row(**_base_conditions())],
            True,
        ),
        (
            "throttled \"0x0\" (sin throttling activo) -> válido",
            [_row(**_base_conditions(throttled_before="0x0", throttled_after="0x0"))],
            True,
        ),
        (
            "swap +10 MB (por debajo del límite) -> válido",
            [_row(**_base_conditions(swap_used_mb_before=100.0, swap_used_mb_after=110.0))],
            True,
        ),
        (
            "temp_c_max=79.9 (justo por debajo del límite) -> válido",
            [_row(**_base_conditions(temp_c_max=79.9))],
            True,
        ),
    ]

    all_passed = True
    for name, rows, expected_pass in cases:
        passed, detail = check_measurement_conditions(rows)
        ok = passed == expected_pass
        all_passed = all_passed and ok
        mark = "✓" if ok else "✗"
        esperado = "válido" if expected_pass else "inválido"
        obtenido = "válido" if passed else "inválido"
        print(f"  [{mark}] {name}: esperado={esperado}, obtenido={obtenido} ({detail})")

    if all_passed:
        print("\n✓ Todos los casos de check_measurement_conditions se comportaron como se esperaba.")
    else:
        print("\n✗ Algún caso no se comportó como se esperaba — revisar arriba.")
        sys.exit(1)


if __name__ == "__main__":
    main()
