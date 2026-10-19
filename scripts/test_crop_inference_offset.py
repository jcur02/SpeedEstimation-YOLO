#!/usr/bin/env python3
"""
Prueba de la Parte 4 (inferencia sobre el recorte de la ROI): las cajas que
devuelve el modelo en coordenadas del recorte deben salir en coordenadas del
cuadro completo, y el desplazamiento tiene que aplicarse **antes** de
cualquier otra lógica (filtro de ROI, punto de contacto del `Track`).

Cubre:
  1. La aritmética del documento: caja (10, 20, 50, 60) con offset (300, 380)
     -> (310, 400, 350, 440).
  2. `ROIFilter.crop_inference_rect()`: márgenes, y recorte a los bordes del cuadro.
  3. `VehicleDetector.detect()` con un modelo falso: el modelo recibe solo el
     recorte, y la caja sale trasladada. Con el recorte apagado, nada cambia.
  4. `VehicleTracker.update()` con un modelo falso: igual, y además el Track
     guarda la caja y el punto de contacto en coordenadas del cuadro completo,
     y el filtro de ROI se evalúa sobre la caja ya trasladada.

Script standalone (no pytest, no hay tests/ en este proyecto): imprime ✓/✗
por caso y sale con código de error si algo falla.

Uso:
    python scripts/test_crop_inference_offset.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from src.detection.detector import VehicleDetector
from src.tracking.track import TimeBase
from src.tracking.tracker import VehicleTracker
from src.utils.roi import ROIFilter, shift_bbox


class _Case:
    """Acumula resultados e imprime ✓/✗ por caso."""

    def __init__(self) -> None:
        self.all_passed = True

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        self.all_passed = self.all_passed and ok
        print(f"  [{'✓' if ok else '✗'}] {name}" + (f": {detail}" if detail else ""))


# ---------------------------------------------------------------- modelos falsos

class _FakeDetectBox:
    """Una caja como la que itera VehicleDetector.detect() en results[0].boxes."""

    def __init__(self, class_id, xyxy, conf):
        self.cls = torch.tensor([float(class_id)])
        self.xyxy = torch.tensor([xyxy], dtype=torch.float32)
        self.conf = torch.tensor([conf], dtype=torch.float32)


class _FakeTrackBoxes:
    """Las cajas con id que lee VehicleTracker.update() en results[0].boxes."""

    def __init__(self, ids, xyxy, confs, clss):
        self.id = torch.tensor(ids, dtype=torch.float32)
        self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
        self.conf = torch.tensor(confs, dtype=torch.float32)
        self.cls = torch.tensor(clss, dtype=torch.float32)


class _FakeResults:
    def __init__(self, boxes):
        self.boxes = boxes


class _FakeModel:
    """Registra la `source` que recibe; devuelve siempre las cajas con las que se armó."""

    def __init__(self, boxes):
        self._boxes = boxes
        self.received = None

    def predict(self, **kwargs):
        self.received = kwargs["source"]
        return [_FakeResults(self._boxes)]

    def track(self, **kwargs):
        self.received = kwargs["source"]
        return [_FakeResults(self._boxes)]


def _make_detector(model):
    det = VehicleDetector.__new__(VehicleDetector)
    det.model = model
    det.confidence_threshold, det.iou_threshold = 0.4, 0.45
    det.device, det.imgsz = "cpu", None
    det.vehicle_classes, det.unify_vehicle_classes = {2: "car"}, False
    det._crop_rect = None
    det.model_id, det.model_input_shape, det._shape_checked = "fake", None, False
    return det


def _make_tracker(model, roi_filter=None):
    trk = VehicleTracker.__new__(VehicleTracker)
    trk.model = model
    trk.tracker_cfg_path, trk.conf, trk.iou = "bytetrack.yaml", 0.4, 0.45
    trk.vehicle_classes, trk.vehicle_class_ids = {2: "car"}, [2]
    trk.unify_vehicle_classes = False
    trk.device, trk.imgsz = "cpu", None
    trk.time_base, trk.source_fps = TimeBase(30.0), 30.0
    trk.roi_filter = roi_filter
    trk.tracks, trk.frames_processed = {}, 0
    trk._crop_rect = None
    trk.model_id, trk.model_input_shape, trk._shape_checked = "fake", None, False
    return trk


def _roi(polygon_norm, frame_size, **margins):
    roi_data = {"roi_polygon": polygon_norm}
    return ROIFilter(roi_data, frame_size, {"roi": margins})


def main() -> None:
    t = _Case()

    # --- 1. Aritmética del documento. ---
    out = shift_bbox([10, 20, 50, 60], (300, 380))
    t.check("shift_bbox (10,20,50,60) + (300,380)", out == [310, 400, 350, 440], f"obtenido={out}")

    # --- 2. Rectángulo de recorte de la ROI. ---
    margins = dict(crop_margin_top_px=120, crop_margin_side_px=96, crop_margin_bottom_px=16)

    # Polígono 300..700 x 300..400 en un cuadro de 1000x500. cv2.boundingRect es inclusivo
    # (w = 700 - 300 + 1 = 401, h = 400 - 300 + 1 = 101), igual que el modo `crop` existente.
    roi = _roi([[0.3, 0.6], [0.7, 0.6], [0.7, 0.8], [0.3, 0.8]], (1000, 500), **margins)
    rect = roi.crop_inference_rect()
    t.check("recorte: márgenes arriba/lados/abajo", rect == (204, 180, 797, 417), f"obtenido={rect}")

    # Polígono pegado a la esquina superior izquierda: los márgenes se recortan a 0.
    roi_tl = _roi([[0.02, 0.05], [0.1, 0.05], [0.1, 0.1], [0.02, 0.1]], (1000, 500), **margins)
    rect = roi_tl.crop_inference_rect()
    t.check("recorte: se acota a x0=0, y0=0", rect[0] == 0 and rect[1] == 0, f"obtenido={rect}")

    # Polígono pegado a la esquina inferior derecha: se acota al tamaño del cuadro.
    roi_br = _roi([[0.9, 0.9], [0.98, 0.9], [0.98, 0.98], [0.9, 0.98]], (1000, 500), **margins)
    rect = roi_br.crop_inference_rect()
    t.check("recorte: se acota a x1=ancho, y1=alto", rect[2] == 1000 and rect[3] == 500, f"obtenido={rect}")

    ratio = roi.crop_inference_area_ratio()
    t.check("recorte: fracción del área", abs(ratio - (797 - 204) * (417 - 180) / (1000 * 500)) < 1e-9, f"{ratio:.4f}")

    # --- 3. VehicleDetector.detect() con un modelo falso. ---
    frame = np.random.default_rng(0).integers(0, 256, size=(576, 1024, 3), dtype=np.uint8)
    crop = (300, 380, 800, 560)

    model = _FakeModel([_FakeDetectBox(2, [10, 20, 50, 60], 0.9)])
    det = _make_detector(model)
    det.set_crop_rect(crop)
    detections = det.detect(frame)
    expected_source = frame[380:560, 300:800]
    t.check(
        "detect() con recorte: el modelo recibe SOLO el recorte",
        model.received.shape == (180, 500, 3) and np.array_equal(model.received, expected_source),
        f"forma recibida={model.received.shape}",
    )
    t.check(
        "detect() con recorte: la caja sale en coordenadas del cuadro completo",
        len(detections) == 1 and detections[0]["bbox"] == [310.0, 400.0, 350.0, 440.0],
        f"bbox={detections[0]['bbox'] if detections else None}",
    )

    model2 = _FakeModel([_FakeDetectBox(2, [10, 20, 50, 60], 0.9)])
    det2 = _make_detector(model2)
    detections2 = det2.detect(frame)
    t.check(
        "detect() SIN recorte: comportamiento de siempre (cuadro completo, caja sin tocar)",
        model2.received is frame and detections2[0]["bbox"] == [10.0, 20.0, 50.0, 60.0],
        f"bbox={detections2[0]['bbox']}",
    )

    det.set_crop_rect(None)
    model.received = None
    det.detect(frame)
    t.check("set_crop_rect(None) vuelve al cuadro completo", model.received is frame)

    # --- 4. VehicleTracker.update() con un modelo falso. ---
    # ROI alrededor de (330, 440) en un cuadro de 1000x500: la caja ya trasladada tiene su punto de
    # contacto ((310+350)/2, 440) = (330, 440) adentro; sin trasladar sería (30, 60), afuera.
    roi_track = _roi([[0.25, 0.8], [0.45, 0.8], [0.45, 0.96], [0.25, 0.96]], (1000, 500))
    tmodel = _FakeModel(_FakeTrackBoxes([7], [[10, 20, 50, 60]], [0.9], [2]))
    trk = _make_tracker(tmodel, roi_filter=roi_track)
    trk.set_crop_rect(crop)
    tracked = trk.update(frame, 0)

    t.check(
        "update() con recorte: el modelo recibe SOLO el recorte",
        tmodel.received.shape == (180, 500, 3) and np.array_equal(tmodel.received, expected_source),
        f"forma recibida={tmodel.received.shape}",
    )
    t.check(
        "update() con recorte: la caja devuelta sale en coordenadas del cuadro completo",
        len(tracked) == 1 and tracked[0]["bbox"] == [310.0, 400.0, 350.0, 440.0],
        f"bbox={tracked[0]['bbox'] if tracked else None}",
    )
    obs = trk.tracks[7].observations[0] if 7 in trk.tracks else None
    t.check(
        "update() con recorte: el Track guarda caja y punto de contacto del cuadro completo",
        obs is not None and obs["bbox"] == [310.0, 400.0, 350.0, 440.0] and obs["ground_point"] == [330.0, 440.0],
        f"bbox={obs['bbox'] if obs else None}, ground_point={obs['ground_point'] if obs else None}",
    )
    t.check(
        "update() con recorte: el filtro de ROI se evalúa sobre la caja YA trasladada (sobrevive)",
        len(tracked) == 1,
        "si el desplazamiento se aplicara después del filtro, esta detección se descartaría",
    )

    tmodel2 = _FakeModel(_FakeTrackBoxes([7], [[10, 20, 50, 60]], [0.9], [2]))
    trk2 = _make_tracker(tmodel2)
    tracked2 = trk2.update(frame, 0)
    t.check(
        "update() SIN recorte: comportamiento de siempre (cuadro completo, caja sin tocar)",
        tmodel2.received is frame and tracked2[0]["bbox"] == [10.0, 20.0, 50.0, 60.0],
        f"bbox={tracked2[0]['bbox']}",
    )

    if t.all_passed:
        print("\n✓ La inferencia sobre el recorte de la ROI traslada las cajas como se espera.")
    else:
        print("\n✗ Algún caso no se comportó como se esperaba — revisar arriba.")
        sys.exit(1)


if __name__ == "__main__":
    main()
