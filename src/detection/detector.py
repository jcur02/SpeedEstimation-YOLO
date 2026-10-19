"""
Detección vehicular basada en modelos YOLO (Ultralytics).
"""
import logging
import os

import cv2
from ultralytics import YOLO

from src.utils.export_info import read_export_input_shape, shape_mismatch_warning
from src.utils.roi import shift_bbox

logger = logging.getLogger(__name__)

# Colores BGR (formato OpenCV) por clase de vehículo, para dibujar las cajas.
_CLASS_COLORS = {
    "car": (0, 255, 0),
    "truck": (255, 100, 0),
    "bus": (0, 165, 255),
    "motorcycle": (0, 255, 255),
}
_DEFAULT_COLOR = (200, 200, 200)


class VehicleDetector:
    """
    Encapsula un modelo YOLO de Ultralytics especializado en detección
    de vehículos.

    Carga el modelo indicado, ejecuta inferencia sobre frames de video,
    filtra únicamente las clases de vehículo relevantes (auto, moto, bus,
    camión) según el config, y provee utilidades para dibujar los
    resultados sobre la imagen.
    """

    def __init__(self, model_id, weights, config):
        """
        Carga un modelo YOLO y lo prepara para inferencia.

        Parámetros:
            model_id (str): identificador corto del modelo (ej. "yolov8n").
            weights (str): nombre del archivo de pesos (ej. "yolov8n.pt").
                Se busca/descarga dentro de la carpeta `paths.models` del
                config; si no existe localmente, Ultralytics lo descarga
                automáticamente ahí.
            config (dict): configuración completa cargada desde config.yaml.

        Retorna:
            None
        """
        self.model_id = model_id
        self.weights = weights
        self.config = config
        self.device = config.get("benchmark", {}).get("device", "cpu")

        detection_cfg = config.get("detection", {})
        self.vehicle_classes = detection_cfg.get("vehicle_classes", {})
        self.confidence_threshold = detection_cfg.get("confidence_threshold", 0.40)
        self.iou_threshold = detection_cfg.get("iou_threshold", 0.45)
        # Nombre de presentación unificado; class_id SIEMPRE queda sin tocar (ver detect()),
        # así que cualquier conteo que agrupe por class_id en vez de class_name (como
        # YOLOBenchmark._process_video o DetectionVisualizer._count_by_class) no se ve
        # afectado por este flag.
        self.unify_vehicle_classes = detection_cfg.get("unify_vehicle_classes", False)
        # None = no pasar imgsz a predict()/track(): Ultralytics usa su default
        # implícito (640), igual que antes de que existiera esta opción.
        self.imgsz = config.get("benchmark", {}).get("imgsz")
        # Rectángulo (x0, y0, x1, y1) del cuadro completo sobre el que se infiere, o None =
        # cuadro completo (comportamiento de siempre). Lo fija quien tenga la ROI, vía
        # set_crop_rect(); ver roi.crop_inference.
        self._crop_rect = None

        models_dir = config.get("paths", {}).get("models", "models/")
        os.makedirs(models_dir, exist_ok=True)
        weights_path = os.path.join(models_dir, weights)

        logger.info("Cargando modelo %s (%s) en dispositivo %s...", model_id, weights_path, self.device)
        self.model = YOLO(weights_path)
        # Un modelo exportado (NCNN, ONNX, ...) no soporta .to(): Ultralytics lo rechaza con
        # TypeError y espera el device directo en predict(), que detect() ya pasa en cada
        # llamada. Solo un modelo PyTorch (.pt) se mueve acá. Mismo criterio que usa
        # Ultralytics internamente (Model._check_is_pytorch_model).
        import torch
        if isinstance(self.model.model, torch.nn.Module):
            self.model.to(self.device)

        # Forma de entrada FIJA de un export (None en un .pt, que es dinámico). Ultralytics la
        # impone siempre: un imgsz pasado a predict() se ignora (ver src/utils/export_info.py).
        self.model_input_shape = read_export_input_shape(weights_path)
        self._shape_checked = False
        if self.model_input_shape is not None and self.imgsz is not None:
            logger.warning(
                "imgsz=%s se ignora para %s: el export tiene forma de entrada fija %s.",
                self.imgsz, model_id, self.model_input_shape,
            )

        try:
            self.num_params = sum(p.numel() for p in self.model.model.parameters())
        except Exception as exc:
            # Un modelo exportado (NCNN, OpenVINO, ...) no siempre expone
            # .model como un nn.Module de PyTorch con .parameters(): acá no
            # hay "parámetros" que contar de la misma forma, no es un error.
            # None (no 0) dice "dato no disponible", no "modelo sin parámetros".
            logger.info("No se pudo contar parámetros del modelo %s (probablemente un formato exportado): %s", model_id, exc)
            self.num_params = None

        if self.num_params is not None:
            logger.info(
                "Modelo %s cargado (%.2f M parámetros) en %s",
                model_id, self.num_params / 1e6, self.device,
            )
        else:
            logger.info("Modelo %s cargado (parámetros no disponibles) en %s", model_id, self.device)

    def set_crop_rect(self, crop_rect):
        """
        Activa (o desactiva) la inferencia sobre un recorte fijo del cuadro
        (`roi.crop_inference`): `detect()` pasa al modelo solo
        `frame[y0:y1, x0:x1]` y suma `(x0, y0)` a las cajas devueltas, así
        que quien llama sigue recibiendo coordenadas del cuadro completo.

        Parámetros:
            crop_rect (tuple[int, int, int, int] | None): `(x0, y0, x1, y1)`
                en píxeles del cuadro completo (`x1`/`y1` exclusivos), tal
                como lo calcula `ROIFilter.crop_inference_rect()`. None
                vuelve a inferir sobre el cuadro completo.

        Retorna:
            None
        """
        self._crop_rect = tuple(int(v) for v in crop_rect) if crop_rect is not None else None

    def detect(self, frame):
        """
        Ejecuta detección de vehículos sobre un frame de video.

        Si hay un recorte activo (`set_crop_rect`), el modelo ve solo ese
        recorte, pero las cajas retornadas ya vienen trasladadas al
        sistema de coordenadas del cuadro completo.

        Parámetros:
            frame (numpy.ndarray): imagen BGR (formato OpenCV), **completa**.

        Retorna:
            list[dict]: lista de detecciones. Cada detección tiene la forma:
                {
                    "class_id": int,
                    "class_name": str,        # "car", "truck", "bus" o "motorcycle"
                    "confidence": float,
                    "bbox": [x1, y1, x2, y2], # coordenadas absolutas en píxeles del cuadro completo
                }
        """
        if self._crop_rect is not None:
            crop_x0, crop_y0, crop_x1, crop_y1 = self._crop_rect
            source = frame[crop_y0:crop_y1, crop_x0:crop_x1]
        else:
            source = frame

        if not self._shape_checked:
            # Una sola vez, con la entrada real (cuadro o recorte): ¿el export fue hecho para esta forma?
            self._shape_checked = True
            warning = shape_mismatch_warning(
                self.model_id, self.model_input_shape, source.shape[0], source.shape[1], self.imgsz or 640,
            )
            if warning:
                logger.warning(warning)

        predict_kwargs = dict(
            source=source,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            device=self.device,
            # Evita cajas duplicadas de clases distintas sobre un mismo objeto: el NMS por
            # defecto de Ultralytics solo compara cajas DENTRO de cada clase, así que una
            # caja "car" y una "truck" casi idénticas sobre el mismo vehículo sobreviven
            # las dos. agnostic_nms las compara entre sí también.
            agnostic_nms=True,
            verbose=False,
        )
        if self.imgsz is not None:
            predict_kwargs["imgsz"] = self.imgsz
        results = self.model.predict(**predict_kwargs)

        detections = []
        if not results or results[0].boxes is None:
            return detections

        for box in results[0].boxes:
            class_id = int(box.cls[0])
            if class_id not in self.vehicle_classes:
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            bbox = [float(x1), float(y1), float(x2), float(y2)]
            if self._crop_rect is not None:
                # Antes de cualquier otra lógica: de acá en adelante todo es del cuadro completo.
                bbox = shift_bbox(bbox, (crop_x0, crop_y0))
            class_name = "vehiculo" if self.unify_vehicle_classes else self.vehicle_classes[class_id]
            detections.append({
                "class_id": class_id,
                "class_name": class_name,
                "confidence": float(box.conf[0]),
                "bbox": bbox,
            })

        return detections

    def synchronize(self):
        """
        Espera a que terminen las operaciones pendientes en el dispositivo.

        En CUDA la inferencia es asíncrona: la llamada al modelo retorna antes de que el
        kernel termine. Actualmente la extracción de detecciones sincroniza de forma
        implícita al convertir tensores a tipos de Python (`int(box.cls[0])`, etc.), pero
        eso solo ocurre si hay al menos una caja detectada. Esta barrera explícita hace la
        medición independiente de ese efecto colateral. En CPU es un no-op.

        Retorna:
            None
        """
        if self.device == "cuda":
            import torch
            torch.cuda.synchronize()

    def draw_detections(self, frame, detections):
        """
        Dibuja las detecciones de vehículos sobre una copia del frame.

        Parámetros:
            frame (numpy.ndarray): imagen BGR original.
            detections (list[dict]): detecciones retornadas por `detect()`.

        Retorna:
            numpy.ndarray: nueva imagen con las bounding boxes, etiquetas
            de clase/confianza y un overlay informativo dibujados encima.
            El frame original no se modifica.
        """
        annotated = frame.copy()

        for det in detections:
            x1, y1, x2, y2 = (int(round(v)) for v in det["bbox"])
            color = _CLASS_COLORS.get(det["class_name"], _DEFAULT_COLOR)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            label = f'{det["class_name"]} {det["confidence"]:.2f}'
            (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            label_top = max(0, y1 - text_h - baseline - 4)
            cv2.rectangle(annotated, (x1, label_top), (x1 + text_w + 4, y1), color, -1)
            cv2.putText(
                annotated, label, (x1 + 2, y1 - baseline - 2 if y1 - baseline - 2 > 0 else text_h),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA,
            )

        overlay_text = f"{self.model_id} | Vehiculos: {len(detections)}"
        (text_w, text_h), baseline = cv2.getTextSize(overlay_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(annotated, (0, 0), (text_w + 20, text_h + 20), (0, 0, 0), -1)
        cv2.putText(
            annotated, overlay_text, (10, text_h + 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA,
        )

        return annotated

    def get_model_info(self):
        """
        Retorna información descriptiva del modelo cargado.

        Retorna:
            dict: {
                "model_id": str,
                "weights": str,
                "parameters_M": float | None,  # parámetros en millones; None si no está disponible
                "device": str,
                "imgsz": int | None,                  # el pedido por CLI, no necesariamente el efectivo
                "model_input_shape": [int, int] | None,  # forma fija de un export; None en un .pt
            }
        """
        return {
            "model_id": self.model_id,
            "weights": self.weights,
            "parameters_M": round(self.num_params / 1e6, 2) if self.num_params is not None else None,
            "device": self.device,
            "imgsz": self.imgsz,
            "model_input_shape": self.model_input_shape,
        }
