#!/usr/bin/env python3
"""
Prueba de la forma de entrada de los modelos exportados (`src/utils/export_info.py`)
y del parseo de `--imgsz` de `scripts/export_models.py`.

Lo central: `natural_input_shape` debe reproducir la forma a la que un `.pt`
procesa una entrada —medida con el modelo real: 576x1024 -> (384, 640) y el
recorte de ROI 199x801 -> (160, 640)—, porque de eso depende el aviso cuando
un export se hizo con otra forma (que fue la causa de que un NCNN exportado a
640x640 diera 4.1 detecciones por cuadro contra 3.6 del `.pt`).

Script standalone (no pytest, no hay tests/ en este proyecto): imprime ✓/✗
por caso y sale con código de error si algo falla.

Uso:
    python scripts/test_export_info.py
"""
import argparse
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.export_models import parse_imgsz  # noqa: E402
from src.utils.export_info import natural_input_shape, read_export_input_shape, shape_mismatch_warning  # noqa: E402


class _Case:
    """Acumula resultados e imprime ✓/✗ por caso."""

    def __init__(self) -> None:
        self.all_passed = True

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        self.all_passed = self.all_passed and ok
        print(f"  [{'✓' if ok else '✗'}] {name}" + (f": {detail}" if detail else ""))


def _raises(fn, exc) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def main() -> None:
    t = _Case()

    # --- natural_input_shape: las dos formas MEDIDAS con el .pt real, más casos de borde. ---
    t.check("cuadro completo 576x1024 -> (384, 640)  [medido en el .pt]", natural_input_shape(576, 1024) == (384, 640))
    t.check("recorte de ROI 199x801 -> (160, 640)    [medido en el .pt]", natural_input_shape(199, 801) == (160, 640))
    t.check("cuadrado 640x640 -> (640, 640)", natural_input_shape(640, 640) == (640, 640))
    t.check("1080x1920 -> (384, 640)", natural_input_shape(1080, 1920) == (384, 640))
    t.check("480x640 (4:3, ya del lado mayor correcto) -> (480, 640)", natural_input_shape(480, 640) == (480, 640))
    t.check("con imgsz=320: 576x1024 -> (192, 320)", natural_input_shape(576, 1024, imgsz=320) == (192, 320))

    # --- shape_mismatch_warning ---
    t.check("sin forma de export conocida (.pt, ONNX) -> sin aviso", shape_mismatch_warning("m", None, 576, 1024) is None)
    t.check("export 384x640 con entrada 576x1024 -> sin aviso", shape_mismatch_warning("m", [384, 640], 576, 1024) is None)
    t.check("export 160x640 con entrada 199x801 (recorte) -> sin aviso", shape_mismatch_warning("m", [160, 640], 199, 801) is None)
    msg = shape_mismatch_warning("yolov8n", [640, 640], 576, 1024)
    t.check(
        "export 640x640 con entrada 576x1024 -> avisa, e indica la forma correcta",
        msg is not None and "[640, 640]" in msg and "[384, 640]" in msg and "--imgsz 384,640" in msg,
    )
    t.check(
        "export de recorte 160x640 con cuadro completo -> avisa",
        shape_mismatch_warning("yolov8s_crop", [160, 640], 576, 1024) is not None,
    )

    # --- read_export_input_shape ---
    with tempfile.TemporaryDirectory() as tmp:
        def write(name, content):
            os.makedirs(os.path.join(tmp, name), exist_ok=True)
            with open(os.path.join(tmp, name, "metadata.yaml"), "w", encoding="utf-8") as f:
                f.write(content)
            return os.path.join(tmp, name)

        t.check("metadata con imgsz [384, 640]", read_export_input_shape(write("a", "imgsz:\n- 384\n- 640\n")) == [384, 640])
        t.check("metadata con imgsz entero 640 -> [640, 640]", read_export_input_shape(write("b", "imgsz: 640\n")) == [640, 640])
        t.check("metadata sin imgsz -> None", read_export_input_shape(write("c", "task: detect\n")) is None)
        t.check("metadata ilegible -> None, sin excepción", read_export_input_shape(write("d", "imgsz: [unclosed\n")) is None)
        os.makedirs(os.path.join(tmp, "sin_metadata"))
        t.check("directorio sin metadata.yaml -> None", read_export_input_shape(os.path.join(tmp, "sin_metadata")) is None)
        pt = os.path.join(tmp, "modelo.pt")
        open(pt, "wb").close()
        t.check("un .pt (archivo) -> None", read_export_input_shape(pt) is None)

    # --- parse_imgsz de export_models.py ---
    t.check("--imgsz 640 -> 640", parse_imgsz("640") == 640)
    t.check("--imgsz 384,640 -> [384, 640]", parse_imgsz("384,640") == [384, 640])
    t.check("--imgsz 0 -> error", _raises(lambda: parse_imgsz("0"), argparse.ArgumentTypeError))
    t.check("--imgsz a,b -> error", _raises(lambda: parse_imgsz("a,b"), argparse.ArgumentTypeError))
    t.check("--imgsz 1,2,3 -> error", _raises(lambda: parse_imgsz("1,2,3"), argparse.ArgumentTypeError))
    t.check("--imgsz -5 -> error", _raises(lambda: parse_imgsz("-5"), argparse.ArgumentTypeError))

    if t.all_passed:
        print("\n✓ La forma de entrada de los exports se calcula y se advierte como se espera.")
    else:
        print("\n✗ Algún caso no se comportó como se esperaba — revisar arriba.")
        sys.exit(1)


if __name__ == "__main__":
    main()
