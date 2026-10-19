# SpeedEstimation-YOLO

Sistema de estimación de velocidad vehicular para cámaras de videovigilancia sobre
hardware embebido de bajo costo (Raspberry Pi 4 / NVIDIA Jetson Nano). Esta primera
fase implementa un **benchmark de detección vehicular** con distintas variantes YOLO
para determinar cuál ofrece el mejor balance entre precisión, velocidad (FPS) y
consumo de recursos, como base para el Trabajo Final de Graduación en Ingeniería en
Computadores del TEC (Costa Rica).

## Estructura del proyecto

```
SpeedEstimation-YOLO/
├── config/
│   └── config.yaml
├── data/
│   └── videos/               ← coloca aquí tus videos .mp4
├── models/                   ← carpeta vacía, los pesos se descargan automáticamente
├── results/
│   ├── benchmarks/           ← CSV y JSON con resultados
│   ├── plots/                ← gráficas comparativas PNG
│   └── frames/                ← frames anotados de muestra (por modelo)
├── src/
│   ├── detection/
│   │   ├── detector.py
│   │   └── benchmark.py
│   └── utils/
│       └── metrics.py
├── scripts/
│   ├── check_gpu.py
│   └── run_benchmark.py
├── notebooks/
│   └── 01_analisis_benchmark.ipynb
├── requirements.txt
└── README.md
```

## Instalación

```bash
# 1. Crear entorno virtual
python -m venv venv
source venv/bin/activate        # Linux/Mac
# o: venv\Scripts\activate      # Windows

# 2. PASO CRÍTICO: instalar PyTorch (por separado del resto de dependencias)
#    Verifica primero tu versión de CUDA con: nvidia-smi

#    Con GPU NVIDIA, CUDA 12.4 (recomendado):
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
#    CUDA 12.1: --index-url https://download.pytorch.org/whl/cu121
#    CUDA 11.8: --index-url https://download.pytorch.org/whl/cu118

#    Sin GPU (solo CPU):
pip install torch torchvision torchaudio

# 3. Instalar el resto de dependencias
pip install -r requirements.txt

# 4. Verificar la instalación
python scripts/check_gpu.py
```

## Uso rápido

```bash
# Coloca un video de prueba en data/videos/, luego:
python scripts/run_benchmark.py --device cpu
```

Si no se indica `--video`, el script usa automáticamente el primer `.mp4` encontrado
en `data/videos/`.

## Argumentos de `run_benchmark.py`

| Argumento      | Tipo | Descripción                                                                 | Default              |
|----------------|------|-------------------------------------------------------------------------------|-----------------------|
| `--video`      | str  | Ruta al video de prueba. Si se omite, se busca el primer `.mp4` en `data/videos/`. | `None` (auto)         |
| `--config`     | str  | Ruta al archivo de configuración.                                             | `config/config.yaml`  |
| `--models`     | str  | Lista de `model_id` separados por coma a evaluar (ej. `yolov8n,yolo11n`).      | `None` (todos)         |
| `--max-frames` | int  | Sobreescribe el número máximo de frames a procesar por video.                | valor de `config.yaml` |
| `--device`     | str  | Dispositivo de inferencia: `cpu` o `cuda`.                                    | valor de `config.yaml` |
| `--roi`        | flag | Activa el filtrado por región de interés (requiere `config/roi.json`, ver `select_roi.py`). | `False`                |
| `--roi-file`   | str  | Ruta del archivo de ROI. Por sí solo **no** activa la ROI: hace falta `--roi` (o `--crop-roi`). | `roi.file` del config  |
| `--repeats`    | int  | Repite la corrida completa N veces y reporta la desviación estándar del `fps_median` entre repeticiones. | `1`                    |
| `--imgsz`      | int  | Tamaño de imagen para `predict()`/`track()`. Sin esta opción no se pasa nada nuevo (el implícito de Ultralytics, 640). | `None`                 |
| `--crop-roi`   | flag | Infiere solo sobre el recorte de la ROI + márgenes (`roi.crop_margin_*_px`), no sobre el cuadro completo; implica la ROI activa. Ver [Modelo optimizado](#modelo-optimizado-exportación-y-recorte-de-roi). | `False`                |

## Formato de los resultados

Cada corrida genera, con un timestamp común `YYYYMMDD_HHMMSS`:

- **`results/benchmarks/frame_data_{timestamp}.csv`** — una fila por frame por
  modelo, con `inference_ms`, `fps`, conteos por clase de vehículo, confianza
  promedio, y uso de CPU/RAM en ese instante.
- **`results/benchmarks/summary_{timestamp}.json`** — resumen estadístico por
  modelo (FPS medio/std/p5/p95, RAM media/pico, CPU media, etc.), junto con
  `video_path`, `system_info` y la configuración completa usada, para trazabilidad.
- **`results/plots/benchmark_{timestamp}.png`** — 4 subplots comparativos (FPS,
  tiempo de inferencia, RAM, vehículos/frame) por modelo.
- **`results/plots/fps_vs_ram_{timestamp}.png`** — scatter de balance FPS vs. RAM.
- **`results/frames/{model_id}/`** — frames anotados de muestra por modelo.
- **`results/benchmark.log`** — log completo de la corrida (nivel INFO).

El notebook `notebooks/01_analisis_benchmark.ipynb` carga automáticamente los
resultados más recientes y genera además `results/benchmarks/tabla_informe.csv`,
la tabla lista para el informe académico.

## Variantes YOLO evaluadas

| model_id  | Descripción                                              |
|-----------|-----------------------------------------------------------|
| `yolov8n` | YOLOv8 Nano — más liviano, mayor velocidad                |
| `yolov8s` | YOLOv8 Small — balance entre velocidad y precisión         |
| `yolov8m` | YOLOv8 Medium — mayor precisión, más pesado                |
| `yolo11n` | YOLO11 Nano — versión más reciente, muy liviana            |
| `yolo11s` | YOLO11 Small — versión más reciente, liviana                |

Los pesos (`.pt`) se descargan automáticamente en `models/` la primera vez que se
usa cada modelo.

## Vista previa de detección en video

Herramienta de **validación cualitativa**, independiente del benchmark: permite ver el
video corriendo con las bounding boxes dibujadas en tiempo real (o exportarlo anotado a
un archivo), para revisar a simple vista que un modelo detecta bien — que no pierde
vehículos entre frames, que las cajas no parpadean, que no confunde clases y que el
umbral de confianza elegido tiene sentido. Los FPS que muestra en pantalla son **solo
informativos**: no son los del benchmark, porque incluyen el costo de dibujar las cajas,
el HUD y renderizar la ventana (o codificar el video de salida).

No escribe nunca en `results/benchmarks/`, `results/plots/` ni `results/frames/`: toda
su salida va a `results/preview/`.

### Argumentos de `preview_detection.py`

| Argumento      | Tipo  | Default                              | Descripción                                                        |
|----------------|-------|---------------------------------------|---------------------------------------------------------------------|
| `--video`      | str   | `None` (auto)                         | Ruta al video. Si se omite, toma el primer `.mp4` de `data/videos/`. |
| `--model`      | str   | `preview.default_model` del config    | `model_id` a usar (debe existir en `detection.models`).             |
| `--compare`    | str   | `None`                                 | Segundo `model_id` para vista lado a lado.                          |
| `--export`     | flag  | `False`                                | Exporta a archivo en vez de abrir ventana.                          |
| `--output`     | str   | `None` (auto)                          | Ruta del archivo de salida en modo export.                          |
| `--codec`      | str   | `preview.export_codec` del config      | Codec del `VideoWriter`.                                            |
| `--conf`       | float | `detection.confidence_threshold` del config | Umbral de confianza, para probar valores en caliente.          |
| `--device`     | str   | `benchmark.device` del config          | `cpu` o `cuda`.                                                      |
| `--start-sec`  | float | `0`                                     | Segundo del video donde empezar.                                    |
| `--max-frames` | int   | `None` (video completo)                | Limita cuántos frames procesar.                                     |
| `--fps`        | int   | `preview.playback_fps` del config      | Limita la tasa de reproducción.                                     |
| `--no-hud`     | flag  | `False`                                 | Arranca con el HUD oculto.                                           |

### Controles de teclado (modo ventana)

| Tecla       | Acción                                                              |
|-------------|-----------------------------------------------------------------------|
| `espacio`   | Pausa / reanuda                                                       |
| `q` / `ESC` | Salir                                                                  |
| `s`         | Guarda el frame anotado actual en `results/preview/snapshots/`        |
| `n` / `→`   | Estando en pausa, avanza exactamente un frame                        |
| `h`         | Muestra/oculta el HUD (o los rótulos, en modo comparación)            |
| `b`         | Muestra/oculta las bounding boxes                                    |
| `+` / `-`   | Sube o baja `playback_fps` en pasos de 5 (mínimo 0 = sin límite)       |
| `r`         | Reinicia el video desde el frame 0                                    |

### Ejemplos de uso

```bash
# Ver el video con el modelo por defecto
python scripts/preview_detection.py

# Un modelo específico, empezando en el segundo 30
python scripts/preview_detection.py --model yolo11n --start-sec 30

# Probar un umbral de confianza más bajo para ver si aparecen vehículos lejanos
python scripts/preview_detection.py --conf 0.25

# Comparar dos modelos lado a lado
python scripts/preview_detection.py --model yolov8n --compare yolov8m

# Exportar un video anotado (para el informe o la defensa)
python scripts/preview_detection.py --model yolov8n --export --max-frames 600

# En Raspberry Pi por SSH (sin display): cae solo a modo exportación
python scripts/preview_detection.py --device cpu --export
```

**Codecs:** si el `.mp4` sale corrupto o de 0 bytes, usa `--codec XVID` con un nombre de
salida terminado en `.avi` (`--output resultado.avi`).

**Raspberry Pi 4:** `cv2.imshow` requiere una instalación de `opencv-python` con soporte
de GUI; en instalaciones headless (por SSH, sin X) conviene usar siempre `--export`. El
script detecta automáticamente la ausencia de display y cae a modo exportación por su
cuenta, pero pasar `--export` explícitamente evita la advertencia y dejará el archivo
donde se indique con `--output`.

## Región de interés (ROI)

Las cámaras suelen encuadrar más que la vía de interés: carril contrario, vehículos
parqueados, un parqueo lateral, una calle de fondo. Todo eso contamina el conteo de
vehículos y, más adelante, contaminaría el seguimiento y produciría velocidades sin
sentido. La ROI delimita esa zona válida con un polígono trazado una sola vez sobre la
escena, que se guarda en disco y se reutiliza en todas las corridas de ese sitio.

**Aclaración conceptual importante: la ROI no acelera la inferencia.** YOLO redimensiona
su entrada a un tamaño fijo (`imgsz`), así que el costo de cómputo no depende del área de
la escena. El beneficio de la ROI es **reducir ruido y falsos positivos**, no ganar FPS.
Cualquier ganancia de rendimiento vendría de bajar `imgsz`, saltar frames o usar un modelo
más liviano — no de recortar la escena.

La única excepción es el modo `crop`, que sí puede **mejorar la precisión** (no la
velocidad): al recortar y reescalar la zona de interés, los vehículos lejanos ocupan más
píxeles de la entrada de la red y se detectan mejor. Vale la pena medir ese efecto.

### Los tres modos

| Modo | Qué hace | Cuándo usarlo |
|---|---|---|
| `filter` (default) | Corre la inferencia sobre el frame completo y descarta después las detecciones fuera del polígono. | Uso general. No afecta la calidad de detección, solo el conteo. |
| `crop` | Recorta el frame al rectángulo envolvente de la ROI antes de correr la inferencia. | Cuando los vehículos lejanos dentro de la ROI son pequeños y se pierden — el recorte los agranda relativamente. |
| `mask` | Ennegrece todo lo exterior al polígono antes de la inferencia. | Solo para comparar empíricamente contra los otros dos; suele **empeorar** las detecciones cerca del borde porque genera una imagen fuera de la distribución de entrenamiento de la red. |

### Supuesto de diseño: cámara fija

La ROI asume que la cámara no se mueve entre la calibración y el uso. Si se reorienta o
se reposiciona, hay que volver a marcarla. El campo `reference_frame_md5` del JSON (más
un thumbnail de referencia guardado aparte) sirve para detectar esto: `select_roi.py
--show` compara el frame actual contra el de referencia y avisa si difieren demasiado.

### Tabla de argumentos de `select_roi.py`

| Argumento | Tipo | Default | Descripción |
|---|---|---|---|
| `--video` | str (múltiple) | auto | Uno o varios videos (rutas o comodines). Default: todos los `.mp4` de `data/videos/`. |
| `--output` | str | `roi.file` del config | Dónde guardar el JSON. |
| `--no-heatmap` | flag | False | Salta el mapa de calor y marca sobre un frame limpio. |
| `--frame-sec` | float | None | Segundo del que se toma el frame de fondo. Default: el frame medio del primer video. |
| `--sample-mode` | str | `uniform` | `uniform`, `middle` o `range`. |
| `--samples` | int | `roi.heatmap.samples` | Cuántos frames muestrear para el mapa de calor. |
| `--model` | str | `roi.heatmap.model` | Modelo usado para acumular el mapa de calor. |
| `--device` | str | del config | `cpu` o `cuda`. |
| `--with-homography` | flag | False | Pide además 4 puntos sobre el asfalto, para la calibración futura. |
| `--show` | flag | False | Solo muestra la ROI ya guardada, sin editarla. |

### Controles del marcado interactivo

| Entrada | Acción |
|---|---|
| Clic izquierdo | Agrega un vértice |
| Clic derecho / `z` | Elimina el último vértice |
| `c` | Borra todos los vértices y reinicia |
| `t` | Alterna el mapa de calor encendido/apagado |
| `Enter` | Cierra el polígono y confirma (requiere ≥ 3 vértices, sin autointersección) |
| `q` / `ESC` | Sale sin guardar, pidiendo confirmación en consola |

### Formato de `roi.json`

Las coordenadas del polígono se guardan **normalizadas en [0, 1]**, no en píxeles, para
que la misma ROI sirva si más adelante se procesa el video a otra resolución (por ejemplo
720p en la Raspberry Pi en vez de 1080p en la máquina de desarrollo):

```json
{
  "version": 1,
  "created_at": "2026-09-10T14:32:07",
  "source_videos": ["data/videos/sitio_a_01.mp4"],
  "frame_size": [1920, 1080],
  "reference_frame_md5": "a3f1...",
  "roi_polygon": [[0.133, 0.352], [0.164, 0.352], [0.208, 0.930], [0.078, 0.930]],
  "homography_points": {
    "image_points": [],
    "world_points": null,
    "notes": "Pendiente: completar world_points en la fase de calibración."
  }
}
```

### Ejemplos de uso

```bash
# Marcar la ROI con mapa de calor sobre todos los videos del sitio
python scripts/select_roi.py --video "data/videos/sitio_a_*.mp4"

# Videos cortos: subir el muestreo y acumular varios
python scripts/select_roi.py --video data/videos/*.mp4 --samples 600

# Marcar también los 4 puntos para la homografía futura
python scripts/select_roi.py --with-homography

# Revisar la ROI guardada y verificar que la cámara no se movió
python scripts/select_roi.py --show

# Usarla
python scripts/preview_detection.py --roi
python scripts/run_benchmark.py --roi
```

Igual que `select_roi.py`, es una herramienta inherentemente interactiva: si `DISPLAY`
no está disponible (sesión SSH sin X, como en la Raspberry Pi), el script lo detecta e
imprime un error explicando que la ROI debe marcarse en una máquina con interfaz gráfica.
El `roi.json` resultante puede copiarse luego a la Raspberry Pi sin volver a marcarlo.

## Seguimiento multi-objeto

Sin identidad persistente no existe la velocidad: la velocidad es el desplazamiento del
**mismo** vehículo entre dos instantes. Hasta acá, el sistema detecta de forma
independiente en cada frame y no tiene forma de saber que el vehículo del frame 100 es
el mismo del frame 130. Esta fase agrega seguimiento multi-objeto (ByteTrack y BoTSORT,
ambos ya integrados en Ultralytics — no se reimplementa ningún algoritmo de seguimiento
a mano), produce trayectorias con identificadores estables, y compara empíricamente
ambos trackers sobre los 5 modelos. El producto principal es un **archivo de
trayectorias** (`results/tracks/*.json`) que será la entrada directa de la etapa de
estimación de velocidad.

### La base de tiempo: el error más peligroso de esta etapa

El tiempo asociado a un frame se calcula siempre como:

```python
t_video = frame_idx / source_fps
```

**Nunca** con `time.time()`, `time.perf_counter()` ni ningún reloj del sistema.

Razón: en la Raspberry Pi 4 el procesamiento correrá más lento que tiempo real — por
ejemplo, 8 FPS procesando un video grabado a 30 FPS. Si el tiempo se midiera con el
reloj de pared, todas las velocidades saldrían subestimadas por un factor cercano a 4.
Es un error **silencioso**: los números resultantes parecen plausibles, simplemente
están mal. Por eso existe la clase `TimeBase` (`src/tracking/track.py`) como punto único
y explícito de cálculo del tiempo. La etapa de velocidad debe leer el campo `t_video` de
cada observación del JSON de trayectorias — nunca recalcularlo con un reloj propio.

### Advertencia metodológica sobre las métricas de calidad

Las métricas estándar de seguimiento multi-objeto (MOTA, HOTA, IDF1, cambios de
identidad reales) requieren **anotaciones manuales de verdad de referencia**, que este
trabajo no posee. Las métricas de `src/tracking/quality.py` son **indicadores
indirectos**, calculados sin verdad de referencia. Son útiles para comparar trackers
entre sí sobre el mismo video, que es exactamente lo que se necesita acá, pero **no son
MOTA ni HOTA y no deben reportarse como tales** en el informe.

### ByteTrack vs. BoTSORT

| | ByteTrack | BoTSORT |
|---|---|---|
| Asociación | IoU + movimiento, dos pasadas por umbral de confianza | Igual que ByteTrack, más compensación de movimiento de cámara (GMC) |
| Re-identificación por apariencia | No | Opcional (`with_reid`, apagado por defecto) |
| Costo | Más liviano | Más pesado — especialmente con `with_reid` activado |
| Cámara fija (este proyecto) | Candidato natural para la RPi4 | El GMC no aporta mucho con cámara fija y cuesta tiempo |
| Cuándo preferirlo | Por defecto, y siempre que el presupuesto de FPS sea ajustado | Escenas con cruces de trayectorias frecuentes o oclusiones muy largas, si sobra presupuesto de cómputo |

La comparación empírica de `scripts/run_tracking_benchmark.py` existe para no tener que
adivinar cuál conviene en el hardware real.

### Argumentos nuevos de `preview_detection.py`

| Argumento | Default | Descripción |
|---|---|---|
| `--track` | `False` | Activa el modo seguimiento. |
| `--tracker` | `tracking.default_tracker` del config | `bytetrack` o `botsort`. |
| `--compare-tracker` | `None` | Segundo tracker (mismo modelo) para vista lado a lado. Requiere `--track`. |
| `--trail` | `tracking.visualization.trail_length` del config | Longitud de la estela en frames. |
| `--no-trail` | `False` | Arranca con las estelas ocultas. |
| `--speed` | `False` | Overlay de velocidad en vivo (km/h junto al ID). Requiere `--track` y una calibración (ver [Vista previa en vivo](#vista-previa-en-vivo)). |
| `--calibration` | `calibration.file` del config | Ruta a `calibration.json` para `--speed`. |

### Argumentos de `run_tracking_benchmark.py`

| Argumento | Tipo | Default | Descripción |
|---|---|---|---|
| `--video` | str | auto | Video a procesar. |
| `--models` | str | todos | Lista de `model_id` separados por coma. |
| `--trackers` | str | `bytetrack,botsort` | Trackers a comparar. |
| `--conf` | float | del config | Umbral de confianza. |
| `--device` | str | del config | `cpu` o `cuda`. |
| `--max-frames` | int | `None` | Limita frames por corrida, para pruebas rápidas. |
| `--fps` | float | `None` | Fuerza los FPS si el video los reporta mal. |
| `--no-save-tracks` | flag | `False` | No escribe los JSON de trayectorias. |
| `--roi` | flag | `False` | Descarta, antes de crear cualquier `Track`, las detecciones cuyo punto de contacto cae fuera de la ROI. |
| `--roi-file` | str | `roi.file` del config | Ruta del archivo de ROI. A diferencia de `run_benchmark.py`, por sí solo **sí** activa la ROI. |
| `--imgsz` | int | `None` | Tamaño de imagen para `track()`. Sin esta opción no se pasa nada nuevo (640 implícito). |
| `--crop-roi` | flag | `False` | Sigue solo sobre el recorte de la ROI + márgenes; implica la ROI activa. Ver [Modelo optimizado](#modelo-optimizado-exportación-y-recorte-de-roi). |

### Controles de teclado (modo seguimiento)

Además de los controles del modo de solo detección (espacio, `q`/ESC, `s`, `n`, `h`,
`b`, `+`/`-`, `r`):

| Tecla | Acción |
|---|---|
| `t` | Muestra/oculta las estelas |
| `i` | Muestra/oculta los IDs |
| `c` | Alterna color por ID / por clase |
| `[` / `]` | Acorta o alarga la estela en pasos de 10 frames |

### Esquema del JSON de trayectorias

Entrada directa de la etapa de estimación de velocidad. Cada observación trae su
`t_video` ya calculado con `TimeBase` — **la etapa de velocidad debe leerlo de acá,
nunca recalcularlo**:

```json
{
  "version": 1,
  "created_at": "2026-09-16T10:22:41",
  "source_video": "data/videos/sitio_a_01.mp4",
  "frame_size": [1920, 1080],
  "source_fps": 29.97,
  "model_id": "yolov8n",
  "tracker": "bytetrack",
  "confidence_threshold": 0.4,
  "smoothing_window": 5,
  "total_frames_processed": 900,
  "tracks": [
    {
      "track_id": 3,
      "class_name": "car",
      "first_frame": 112, "last_frame": 268,
      "first_seen_t": 3.737, "last_seen_t": 8.942,
      "length_frames": 157,
      "total_displacement_px": 842.3,
      "is_stationary": false,
      "observations": [
        {"frame_idx": 112, "t_video": 3.737, "bbox": [820, 410, 910, 470],
         "confidence": 0.86, "ground_point": [865.0, 470.0]}
      ]
    }
  ]
}
```

### Guía de lectura visual: ¿el tracker está funcionando?

- **Colores estables**: si un vehículo conserva su color a lo largo de toda la escena,
  el seguimiento es correcto. Si cambia de color a media cuadra, acaba de ocurrir un
  cambio de identidad — a simple vista, sin necesitar ninguna métrica.
- **Estelas continuas y suaves**: una estela quebrada o que salta bruscamente de lugar
  indica una asociación errónea entre frames.
- **IDs que no saltan entre vehículos cercanos**: en cruces o adelantamientos, el ID
  debe seguir al mismo vehículo, no "pegarse" al más cercano del frame siguiente.
- **Comportamiento en oclusiones** (un vehículo pasa detrás de un poste, otro vehículo,
  o sale del encuadre y vuelve a entrar): si recupera su ID original, el `track_buffer`
  del tracker está bien calibrado para esa oclusión. Si arranca un ID nuevo, subí
  `track_buffer` en `config/trackers/{bytetrack,botsort}.yaml` — es **el parámetro más
  relevante para oclusiones**. Si en cambio dos vehículos distintos terminan compartiendo
  un ID, `track_buffer` está probablemente demasiado alto para la densidad de tráfico de
  la escena; bajalo.
- **Falsos arranques de ID** (un ID nuevo aparece sin que haya un vehículo nuevo en
  escena): subí `new_track_thresh`.

### Cómo leer la comparación y la gráfica de compromiso

`scripts/run_tracking_benchmark.py` genera `results/plots/tracking_tradeoff.png`: FPS
contra `identity_instability` (el indicador indirecto de cambios de identidad), con cada
combinación modelo+tracker etiquetada. Es la gráfica que justifica la elección final y
la que va al informe: la combinación ideal está arriba (más FPS) y a la izquierda (menor
inestabilidad); todo lo demás es un compromiso entre ambos ejes. `tracking_quality.png`
desglosa `identity_instability` y `fragment_ratio` por combinación, y
`tracking_fps_comparison.png` muestra el FPS puro de cada modelo agrupado por tracker.
La tabla en consola también reporta el overhead de tracking sobre la detección pura del
mismo modelo (si existe un benchmark de detección previo en `results/benchmarks/`), para
cuantificar cuánto cuesta agregar seguimiento en la Raspberry Pi.

### Ejemplos de uso

```bash
# Ver el seguimiento con estelas
python scripts/preview_detection.py --track --tracker bytetrack

# Comparar los dos trackers lado a lado
python scripts/preview_detection.py --track --tracker bytetrack --compare-tracker botsort

# Matriz completa 5 modelos x 2 trackers
python scripts/run_tracking_benchmark.py

# Prueba rápida
python scripts/run_tracking_benchmark.py --models yolov8n --max-frames 300

# Exportar video anotado con IDs y estelas para el informe
python scripts/preview_detection.py --track --export
```

## Calibración por homografía

**Esta fase no calcula velocidades.** Toma las trayectorias en píxeles que ya produce el
seguimiento (`results/tracks/*.json`) y prepara la pieza que falta para convertirlas a
metros: una matriz de homografía. La estimación de velocidad en sí es una fase posterior
y separada.

Una homografía es una transformación 2D que mapea cualquier punto **del plano de la
calzada** en la imagen a su coordenada métrica real. No hace falta calibrar los parámetros
intrínsecos de la cámara (distancia focal, distorsión de lente) porque no se reconstruye
una escena 3D completa — solo se necesita la relación entre un plano (la calle) visto en
perspectiva y su versión plana en metros, y cuatro o más puntos de correspondencia bastan
para resolverla.

**Supuesto central, y hay que subrayarlo: la homografía solo es válida para puntos sobre
el plano de la calzada.** Un vehículo en una rampa, un puente o cualquier otro plano
produce, con esta misma matriz, una conversión a metros sin sentido — la homografía no
sabe que ese punto no está sobre el asfalto, simplemente proyecta como si lo estuviera.

Una calibración silenciosamente mala produce velocidades que **parecen razonables pero
están sistemáticamente equivocadas** (todas un 20% más altas, por ejemplo) sin que nada se
vea roto en el camino. Por eso la herramienta dedica tanto esfuerzo a cuantificar la
confiabilidad (validación cruzada, mapa de escala, vista cenital) como a calcular la
matriz en sí.

### Cómo obtener las coordenadas de cada punto

Clic derecho sobre el punto exacto en Google Maps y elegir las coordenadas: eso entrega
la precisión necesaria (7+ decimales). **Menos de 5 decimales se rechaza automáticamente**
— con 4 decimales el error posicional ya supera el metro, y eso arruina la calibración sin
que se note hasta que las velocidades salgan mal. En la séptima cifra decimal cada unidad
vale aproximadamente un centímetro.

**Formatos aceptados en el campo de coordenadas del selector:** se puede pegar el texto tal
cual lo entrega Google Maps, con o sin espacios, con coma o solo espacio como separador, y
con o sin el símbolo de grado:

```
9.8574123, -83.9112345
9.8574123,-83.9112345
9.8574123 -83.9112345
9.8574123°, -83.9112345°
```

Si el primer valor pegado no puede ser una latitud válida (magnitud mayor que 90) pero el
segundo sí, el selector asume que se pegaron invertidos (longitud, latitud) y ofrece
intercambiarlos en vez de solo rechazar el punto.

Qué puntos elegir: marcas pintadas sobre el asfalto — esquinas de cruces peatonales,
extremos de líneas discontinuas, bordes de flechas viales. **Evitá bases de postes o
esquinas de edificios**: si se comparan contra una imagen satelital, esos objetos altos
aparecen con la base desplazada porque la imagen no está perfectamente ortorectificada, y
el punto marcado en la aérea termina correspondiendo a un lugar distinto del real.
Repartí los puntos por toda la zona de interés — cerca y lejos de la cámara, izquierda y
derecha — nunca agrupados en una sola esquina: la homografía **extrapola** fuera de la
zona cubierta por los puntos, y la extrapolación en perspectiva se degrada rápido.

**Por qué marcar 6 u 8 puntos en vez de 4:** con exactamente 4 puntos el ajuste es exacto
y el error de reproyección sobre esos mismos puntos es cero por definición, sin importar
cuán mala sea la calibración — una homografía tiene 8 grados de libertad y 4 puntos
aportan exactamente 8 ecuaciones. Sin puntos sobrantes no hay forma de medir la capacidad
real de generalizar. Con 6 u 8 puntos, la validación cruzada (dejar uno fuera, ajustar con
el resto, medir el error sobre el excluido) sí es posible y es la métrica que de verdad
importa.

### Arquitectura: archivo primero, imagen aérea opcional

La fuente de verdad es un archivo de puntos de correspondencia; el cálculo de la
homografía lee ese archivo y nada más — funciona sin red, sin llave de API y sin interfaz
gráfica, porque el destino final es una Raspberry Pi que puede correr sin conexión. La
imagen aérea es un front-end opcional dentro del mismo selector gráfico, cuyo único trabajo
es calcular esas coordenadas con un clic en vez de tipearlas o pegarlas a mano; sin llave de
MapTiler configurada, la pestaña aérea simplemente no aparece y nada se rompe — el campo de
texto sigue siendo la única vía de entrada, se llene a mano o con un clic sobre la aérea. La
imagen aérea se descarga una sola vez y se guarda en disco junto a un `.meta.json` con su
centro, zoom y tamaño — a partir de ahí el selector funciona sin red.

**La llave de MapTiler va en la variable de entorno `MAPTILER_KEY`, nunca en el
repositorio ni en el código.**

### Las dos formas de obtener los puntos

| Forma | Cómo se activa | Cuándo usarla |
|---|---|---|
| Selector gráfico (Tkinter) | Sin `--no-gui` (default) | Clic sobre la cámara, coordenadas pegadas o tecleadas en un campo de texto. Con `--points`, arranca con esos puntos ya cargados para editarlos. Si hay imagen aérea disponible (`--fetch-aerial`/`--aerial`, o ya cacheada), agrega una pestaña donde un clic calcula la lat/lon en vez de escribirla. Requiere interfaz gráfica (y Tkinter instalado). |
| CSV sin interfaz | `--points archivo.csv --no-gui` | La vía reproducible y apta para equipos sin pantalla: el CSV se versiona en el repositorio y no abre ninguna ventana. |

### Tabla de argumentos de `scripts/calibrate.py`

| Argumento | Default | Descripción |
|---|---|---|
| `--video` | auto | Video del que se toma el frame de referencia. |
| `--frame-sec` | frame medio | Segundo del frame de referencia. |
| `--points` | None | CSV de puntos ya preparado. Sin `--no-gui`, abre el selector con esos puntos cargados para editarlos; con `--no-gui`, los usa directamente sin abrir ventana. |
| `--aerial` | None | Imagen aérea ya descargada (con su `.meta.json`). |
| `--fetch-aerial` | False | Descarga la imagen aérea vía MapTiler. |
| `--center` | None | `lat,lon` del centro para la descarga. |
| `--zoom` | 20 | Zoom de la descarga. |
| `--method` | `least_squares` | `least_squares` o `ransac` (umbral en **metros**, no píxeles). |
| `--output` | `config/calibration.json` | Dónde guardar. |
| `--verify` | False | Modo verificación sobre una calibración existente. |
| `--show` | False | Muestra la calibración guardada y sus reportes. |
| `--no-gui` | False | Fuerza el modo sin interfaz gráfica. Requiere `--points`; no abre ninguna ventana. |

### Controles del selector gráfico

| Entrada | Acción |
|---|---|
| Clic izquierdo sobre el lienzo | Marca (o reubica, si ya había uno pendiente) el punto pendiente; el foco salta al campo de coordenadas |
| Rueda del mouse | Acerca/aleja centrado en el cursor (1.2× por paso, entre 0.25× y 8×) |
| Arrastre con botón derecho o rueda presionada | Desplaza la vista |
| `f` | Ajusta la imagen completa a la ventana |
| `Ctrl+V` / botón "Pegar" | Pega el portapapeles en el campo de coordenadas |
| `Enter` (en el campo) | Confirma el punto pendiente (equivale a "Agregar punto"/"Guardar cambios") |
| `Ctrl+Z` | Deshace el último punto agregado |
| `Supr` | Borra el punto seleccionado en la lista (reasigna las letras) |
| `Ctrl+S` | Guarda y sale |
| `Escape` / cerrar la ventana | Sale, pidiendo confirmación si hay puntos sin guardar |

Si hay pestaña aérea: hacer clic primero sobre la cámara (crea el punto pendiente), cambiar
a la pestaña "Aérea" y hacer clic sobre el punto correspondiente rellena el campo de
coordenadas automáticamente, con siete decimales. Se revisa y se confirma igual que si se
hubiera pegado a mano — es el mismo campo de texto en los dos casos.

El panel "Calidad" del costado se recalcula después de cada punto agregado, editado o
borrado (a partir del cuarto): reproyección media, validación cruzada (desde el quinto
punto), y cobertura del casco convexo, cada uno coloreado en verde/ámbar/rojo según los
umbrales de `calibration.thresholds`. El punto de peor residuo se resalta en la lista y en
el lienzo — casi siempre señala el decimal mal copiado o la esquina mal identificada. El
selector guarda un borrador (`points.draft.csv`) después de cada punto confirmado, y lo
ofrece recuperar si el programa se cerró de forma inesperada.

**Tkinter en Linux:** en algunas distribuciones se instala aparte
(`sudo apt install python3-tk`). Si falta, `calibrate.py` lo detecta al arrancar y sugiere
preparar un CSV y usar `--points archivo.csv --no-gui` mientras tanto — la única vía sin
interfaz gráfica, apta también para equipos sin pantalla (como la Raspberry Pi por SSH).

| `--verify` | Acción |
|---|---|
| Clic (dos, sobre la cámara) | Mide la distancia métrica entre ambos puntos |
| `c` | Reinicia el par actual |
| `q` / `ESC` | Sale |

### Formato del CSV (`config/points_example.csv`)

```
label,px,py,lat,lon,note
A,820,410,9.8574123,-83.9112345,esquina NE del cruce peatonal
B,1100,415,9.8574087,-83.9111890,esquina NO del cruce peatonal
```

### Formato de `config/calibration.json`

```json
{
  "version": 1,
  "created_at": "2026-09-23T11:04:22",
  "source_video": "data/videos/sitio_a_01.mp4",
  "frame_size": [1920, 1080],
  "reference_frame_md5": "a3f1...",
  "geo_model": "local_enu_wgs84",
  "origin": {"lat": 9.8574123, "lon": -83.9112345, "label": "A"},
  "points": [
    {"label": "A", "pixel": [820, 410], "latlon": [9.8574123, -83.9112345],
     "world_m": [0.0, 0.0], "residual_m": 0.08, "used_in_fit": true,
     "note": "esquina NE del cruce peatonal"}
  ],
  "homography": [["...", "...", "..."]],
  "homography_inv": [["...", "...", "..."]],
  "quality": { "reprojection_mean_m": 0.11, "leave_one_out": { "mean_m": 0.19 } },
  "scale": {"min_cm_per_px": 2.4, "max_cm_per_px": 26.8, "at_centroid_cm_per_px": 7.1}
}
```

### Cómo leer la vista cenital (`results/calibration/birdseye.png`)

**La verificación visual más convincente de todas.** Rectifica el frame completo al plano
métrico con una rejilla de un metro. Si la calibración es correcta, los bordes de la calle
salen **rectos y paralelos**, y el ancho del carril se mantiene constante de cerca a lejos.
Si los bordes convergen, se curvan, o el carril se ensancha con la distancia, la
calibración está mal — y eso se ve en dos segundos, sin leer un solo número. El mapa de
escala (`scale_map.png`) complementa esto mostrando en qué zonas la escala (cm/píxel) es
confiable (dentro del casco convexo de los puntos) y dónde es pura extrapolación.

### Guía de diagnóstico

| Síntoma | Qué significa | Qué hacer |
|---|---|---|
| Reproyección baja, validación cruzada alta | Sobreajuste: el ajuste luce bien sobre los puntos usados pero no generaliza | No confiar en la calibración; revisar la distribución de los puntos, no solo sus coordenadas |
| Un punto con residuo muy superior al resto | Decimal mal copiado, o esquina mal emparejada entre cámara y aérea | Revisar ese punto puntual (el reporte lo señala como `worst_point_label`) |
| Todos los residuos altos y parecidos | Puntos fuera del plano de la calzada, o sistema de coordenadas mal construido | Revisar que todos los puntos estén sobre el asfalto y que el origen/orden sea consistente |
| Vista cenital con bordes que convergen | Homografía inválida pese a residuos bajos | Volver a marcar con puntos mejor repartidos en profundidad |
| Escala sobre el umbral en la zona de interés | Esa franja de la imagen no sirve para medir velocidad con suficiente precisión | Acercar la zona de medición o reubicar/acercar la cámara |

### Qué expone `CalibratedPlane` a la fase de velocidad

- `to_world(points_px)` / `to_pixel(points_m)`: conversión vectorizada píxel ↔ metro.
- `scale_at(px, py)`: metros por píxel en un punto dado (útil para propagar incertidumbre).
- `frame_size`, `quality`: metadatos de la calibración usada.
- `check_frame(frame)`: advierte (no falla) si el frame actual no coincide con el de
  referencia — señal de que la cámara pudo haberse movido y conviene recalibrar.

### Ejemplos de uso

```bash
# Selector gráfico, con pestaña aérea (descarga la imagen la primera vez)
export MAPTILER_KEY=...
python scripts/calibrate.py --fetch-aerial --center 9.8574,-83.9112 --zoom 20

# Selector gráfico, sin API (solo cámara)
python scripts/calibrate.py

# Reabrir el selector con puntos ya marcados, para revisarlos o agregar más
python scripts/calibrate.py --points config/points.csv

# Desde un CSV versionado, sin abrir ventana (reproducible, apto para equipos sin pantalla)
python scripts/calibrate.py --points config/points.csv --no-gui

# Verificar la escala midiendo una distancia conocida
python scripts/calibrate.py --verify

# Ver los reportes de una calibración ya hecha
python scripts/calibrate.py --show
```

Igual que `select_roi.py`, el selector gráfico es inherentemente interactivo: sin `DISPLAY`
disponible (o sin Tkinter instalado), el script lo detecta e indica preparar un CSV y usar
`--points archivo.csv --no-gui` en su lugar. El `calibration.json` resultante puede copiarse
luego a la Raspberry Pi sin volver a calibrar.

## Estimación de velocidad

Última fase del pipeline: convierte las trayectorias de `results/tracks/*.json` a velocidades
en km/h, usando la homografía de `config/calibration.json`. **No hace nada con las cámaras ni
con YOLO** — es puramente el análisis numérico de trayectorias ya calibradas.

### Dos decisiones que hay que poder defender

**A. El tiempo sale siempre de `t_video`, nunca de un reloj.** Cada observación de una
trayectoria ya trae su instante calculado en la fase de seguimiento como
`frame_idx / source_fps`. Se usa tal cual. **Nunca** se recalcula con `time.time()`,
`time.perf_counter()` ni ningún reloj del sistema: en la Raspberry Pi el procesamiento correrá
más lento que tiempo real, y medir con el reloj de pared subestimaría todas las velocidades por
el cociente entre ambas tasas. Es un error silencioso — los números salen plausibles,
simplemente están mal.

**B. La distancia acumulada no es el estimador principal — y es contraintuitivo.** La forma
natural de estimar velocidad es sumar las distancias entre puntos consecutivos y dividir entre
el tiempo. **Está sesgada hacia arriba, y el sesgo crece con el ruido.** La longitud de arco es
una suma de magnitudes siempre positivas: cada perturbación aleatoria del punto de contacto
*agrega* recorrido, nunca lo quita. Un vehículo perfectamente quieto con ruido de medición
acumula distancia y aparenta moverse. El estimador correcto (`window`, el default) ajusta
**posición contra tiempo** por mínimos cuadrados sobre una ventana deslizante: las pendientes de
`x(t)` e `y(t)` forman el vector velocidad, y el ruido de media cero se cancela en el ajuste en
vez de acumularse. El banco sintético (`--self-test`) lo demuestra numéricamente: con el mismo
ruido, el estimador de ventana se mantiene centrado en cero mientras el acumulado se dispara
(ver `estimator_bias.png`).

### Por qué el suavizado va en metros y no en píxeles

Una ventana de suavizado uniforme en píxeles equivale a una ventana que en metros vale mucho más
en la zona lejana de la escena que en la cercana — el mismo desplazamiento de un píxel
representa centímetros cerca de la cámara y puede representar decímetros lejos. Suavizar ya en
el espacio métrico aplica el mismo criterio físico (una distancia fija en metros) en toda la
escena. Si el seguimiento ya suavizó en píxeles (`tracking.smoothing_window` > 1), configurá ese
valor en `0` al regenerar las trayectorias para no encadenar dos suavizados con dos criterios
distintos.

### El banco de pruebas sintético

La calibración real de un sitio puede tardar en estar lista (o directamente no existir todavía).
`--self-test` no depende de ella en absoluto: construye su propia homografía a partir de
parámetros explícitos de cámara (altura, inclinación, distancia focal) y genera trayectorias con
velocidad **exactamente conocida**, en dos geometrías representativas:

- **Longitudinal** — la cámara mira a lo largo de la vía. Escala muy desigual (el mismo píxel de
  ruido vale centímetros cerca y metros lejos), mala resolución en profundidad.
- **Transversal** — la cámara mira perpendicular a la vía. Escala pareja, buena resolución.

Esta separación permite responder por separado dos preguntas que con datos reales quedan
confundidas: cuánto error introduce el **estimador** en sí, y cuánto introducen la
**calibración** y el **seguimiento**. Las trayectorias sintéticas tienen exactamente la misma
forma que las reales, así que el estimador las procesa con el mismo código, sin ninguna ruta
especial de "modo prueba".

El barrido agrega con la **mediana**, no el promedio: cerca del punto de fuga de una cámara con
inclinación baja, la escala metros/píxel crece sin cota, y unas pocas repeticiones con error
enorme (legítimas, no un bug) dominarían un promedio y taparían el comportamiento típico.

### Guía de interpretación: sesgo contra dispersión (validación)

Es la lectura central de `--validate`, y va también en el informe:

> El **sesgo** y la **dispersión** señalan causas distintas y se corrigen distinto.
>
> Sesgo grande con dispersión pequeña —todos los valores desviados en proporción similar—
> indica un **error de escala en la calibración**. Es sistemático y se corrige revisando las
> coordenadas del mundo, no tocando el estimador ni el seguimiento.
>
> Sesgo cercano a cero con dispersión grande indica **ruido de detección y seguimiento**. Se
> ataca con ventana de ajuste más larga, más suavizado, o restringiendo la zona de medición a
> donde la escala es favorable.
>
> Ambos grandes: revisar primero la calibración, porque el sesgo puede estar enmascarando el
> diagnóstico de la dispersión.

### Formato del CSV de referencia (`config/speed_reference_example.csv`)

```csv
video,track_id,speed_ref_kmh,method,baseline_m,frame_in,frame_out,notes
sitio_a_01.mp4,7,42.3,manual_baseline,22.4,318,375,"sedán gris"
```

`method` distingue procedencias (`manual_baseline`, `gps`, `radar`) para poder analizarlas por
separado. Un emparejamiento bajo entre referencia y estimaciones **es en sí un hallazgo**:
significa que el seguimiento perdió vehículos que el ojo humano sí identificó.

### Tabla de argumentos de `scripts/estimate_speed.py`

| Argumento | Default | Descripción |
|---|---|---|
| `--tracks` | auto | Archivo de trayectorias. Default: el más reciente de `results/tracks/`. |
| `--calibration` | del config | Ruta a `calibration.json`. |
| `--estimator` | `window` | `window`, `endpoint` o `cumulative`. |
| `--window` | del config | Ancho de la ventana, en segundos. |
| `--output` | auto | Prefijo de los archivos de salida. |
| `--validate` | None | CSV de referencia; activa el módulo de validación. |
| `--self-test` | False | Corre el banco sintético. **No requiere calibración.** |
| `--all-estimators` | False | Calcula los tres y genera la comparación. |
| `--min-speed` | del config | Velocidad mínima para considerar el track en movimiento. |
| `--force` | False | Continúa aunque la calidad de la calibración esté bajo el umbral (la advertencia queda igual en la salida escrita). |

### Limitaciones declaradas

- El punto de contacto es una **aproximación** de dónde tocan las llantas, y se desplaza según
  el ángulo de visión del vehículo (más notorio en vehículos altos o vistos de perfil cerrado).
- La homografía **solo es válida sobre el plano de la calzada** — nada fuera de ese plano.
- La precisión se degrada con la distancia a la cámara, por el gradiente de escala.
- La geometría de la instalación (altura, ángulo, orientación respecto a la vía) impone un piso
  de error que ningún ajuste de software puede bajar — el banco sintético lo cuantifica.

### Saltos imposibles: qué se conserva de la trayectoria

Un salto entre observaciones consecutivas que implique más de `speed.filters.max_plausible_kmh`
casi siempre es un cambio de identidad (típicamente durante una oclusión). Con
`speed.trim_on_jump: true` (el default), cada salto **parte** la trayectoria y se conserva solo
el segmento contiguo de mayor duración: los puntos previos al salto, que pertenecen al segmento
corrupto, ya no sesgan el promedio. Las banderas `salto_imposible:N` e `id_switch_suspected`
siguen apareciendo, más `segmento_recortado:K` (K = observaciones descartadas por el recorte);
si lo que queda no alcanza `min_observations` o `min_distance_m`, la trayectoria es inválida y
el `rejection_reason` lo dice. Con `trim_on_jump: false` se vuelve al comportamiento anterior
(solo se descarta el punto de llegada del salto).

### Ejemplos de uso

```bash
# Validar el estimador sin calibración
python scripts/estimate_speed.py --self-test

# Estimar sobre trayectorias reales
python scripts/estimate_speed.py --tracks results/tracks/yolov8n_bytetrack_sitio_a_01.json

# Comparar los tres estimadores
python scripts/estimate_speed.py --all-estimators

# Validar contra mediciones manuales
python scripts/estimate_speed.py --validate config/speed_reference.csv
```

### Vista previa en vivo

`scripts/estimate_speed.py` es el análisis riguroso (filtra, usa la trayectoria completa, genera el
informe). Para una inspección visual rápida, `preview_detection.py --track` puede mostrar un `km/h`
aproximado junto a cada ID:

```bash
python scripts/preview_detection.py --track --speed
python scripts/preview_detection.py --track --speed --calibration config/otra_calibracion.json
```

Requiere `--track` (la velocidad se calcula sobre la trayectoria de un ID persistente) y una
calibración ya hecha con `scripts/calibrate.py`. Si la resolución del video no coincide con la de
la calibración, falla con un error claro en vez de mostrar números con escala equivocada. Tecla
`v` la muestra/oculta en vivo.

**Es una lectura aproximada, no la cifra del informe:** usa `SpeedEstimator.estimate_instantaneous()`,
que ajusta sobre una ventana hacia **atrás** (no centrada — en vivo no hay observaciones futuras) y
**no aplica el filtrado** de zona calibrada/escala/saltos imposibles. El número de un track recién
aparecido puede tardar una fracción de segundo en estabilizarse mientras se acumulan las primeras
observaciones. Para el número que va al informe, siempre `scripts/estimate_speed.py`.

### Guía de diagnóstico sobre datos reales

| Patrón | Qué revisar |
|---|---|
| Muchos tracks descartados por "fuera de zona calibrada" | El casco convexo de los puntos de calibración no cubre la vía — marcá más puntos, mejor repartidos. |
| Velocidades sistemáticamente altas o bajas | Error de escala en la calibración — no es un problema del estimador. |
| Dispersión alta con sesgo nulo | Ruido de seguimiento — probá más suavizado o una ventana más ancha. |
| Perfiles de velocidad con picos aislados | Cambios de identidad (ID switch) o suavizado insuficiente. |
| `r_squared` bajo de forma generalizada | Calibración mala, o vehículos que realmente aceleran/frenan/giran (no es necesariamente un error). |

## Modelo optimizado: exportación y recorte de ROI

Dos vías para abaratar la inferencia en la Raspberry Pi 4. Ambas están **desactivadas
por defecto**: sin las banderas nuevas, los comandos de siempre dan los mismos resultados.

**Vía A — modelo exportado (NCNN u ONNX).** La forma de entrada de un export es **fija**:
exportá con la forma real de lo que vas a inferir.

```bash
python scripts/export_models.py --models yolov8n,yolov8s --imgsz 384,640              # cuadro completo (1024x576)
python scripts/export_models.py --models yolov8n,yolov8s --imgsz 160,640 --tag crop   # recorte de ROI (~801x199)

python scripts/run_benchmark.py --models yolov8n_ncnn --device cpu --roi
python scripts/run_benchmark.py --models yolov8n_ncnn_crop --device cpu --crop-roi
```

*Por qué la forma importa.* Un `.pt` usa forma dinámica: procesa un cuadro de 1024×576 a
384×640 y el recorte de ROI de 801×199 a 160×640 (medido enganchando el `forward`). Un export
es estático y Ultralytics **siempre** impone su forma (un `imgsz` pasado después a
`predict()`/`track()` se ignora). Con el default cuadrado 640×640, el modelo recibe un tensor
con 44 % de relleno gris para el cuadro completo y 75 % para el recorte, y detecta distinto:
en 100 cuadros con `yolov8n`, 4.09 detecciones por cuadro contra 3.59 del `.pt`, por 67
detecciones marginales de más (confianza mediana 0.43, apenas sobre el umbral de 0.40). Con el
export a 384×640 las detecciones son **idénticas** a las del `.pt` (3.59 contra 3.59, IoU 1.000,
diferencia de confianza 0.000). Sobre el video completo (3211 cuadros, `yolov8s`, ByteTrack,
ROI) el export a 384×640 reproduce los tracks del `.pt` —12 tracks, IoU 1.000, velocidades
idénticas— y el de 160×640 hace lo mismo con el recorte de ROI. Por eso el detector y el tracker avisan una vez si la forma fija
del export no es la que un `.pt` usaría para la entrada real, y el summary registra
`model_input_shape`. Cada export trae un `export_info.json` con las versiones exactas de
`ultralytics`, `ncnn`, `pnnx` y `torch`, y el `ncnn_version` queda también en
`measurement_conditions.platform`.

El export queda junto a los pesos originales en `models/` (NCNN es un directorio, ONNX un
archivo; con `--tag` el nombre es `yolov8s_crop_ncnn_model`, porque Ultralytics decide el
formato buscando la subcadena `_ncnn_model`). Las entradas están en `detection.exported_models`
de `config.yaml`, y esa lista **nunca** corre por defecto: se piden por `id` con `--models`.
En un modelo exportado `parameters_M` queda en `null` (no hay un módulo de PyTorch que contar)
y el dispositivo se pasa directo en cada inferencia. NCNN está optimizado para ARM: en una PC
x86 puede salir *más lento* que el `.pt`, así que la comparación de velocidad que importa es
la que se hace en la Pi.

Para comprobar que un export (o el recorte) ve lo mismo que el `.pt`, generá los tracks de las
dos configuraciones sobre el mismo video y compará:

```bash
python scripts/compare_tracks.py results/tracks/referencia.json results/tracks/candidato.json --speeds
```

Mide el IoU de las cajas cuadro a cuadro, empareja los tracks y compara las velocidades por
vehículo.

**Vía B — inferir solo sobre el recorte de la ROI** (`--crop-roi`, o `roi.crop_inference:
true`). El modelo procesa el rectángulo envolvente de la ROI más los márgenes
`roi.crop_margin_top_px` / `_side_px` / `_bottom_px` (los vehículos sobresalen hacia arriba
de la calzada, y uno que entra a la ROI tiene media carrocería afuera), no el cuadro
completo. Con el video de prueba el recorte es ~27 % del cuadro. A las cajas se les suma el
desplazamiento del recorte **antes** de cualquier otra lógica (filtro de ROI, punto de
contacto, seguimiento, JSON de tracks), así que todo lo posterior recibe coordenadas del
cuadro completo. Implica la ROI activa, y el summary registra `crop_inference`, `crop_rect` y
`crop_area_ratio`. Con un export, el recorte se usa con el export hecho para esa forma
(`--imgsz 160,640`).

**Overhead de seguimiento y su baseline.** El overhead es una resta entre dos mediciones, y solo
significa algo si ambas miden lo mismo: el baseline de detección tiene que coincidir con la
corrida de seguimiento en **modelo, dispositivo, estado de recorte y número de cuadros medidos**
(se elige por combinación, después de medir). Si no hay uno comparable, el overhead queda en
`null` con una advertencia que dice qué faltó y qué comando lo genera. El verificador marca la
corrida como inválida si el overhead es menor que −1.0 ms (baseline mal elegido); entre −1.0 y
0 ms es solo una advertencia, porque en GPU el overhead real (~0.2–0.5 ms) está dentro del
ruido entre corridas.

**Condiciones de medición.** El summary de cada modelo trae un bloque
`measurement_conditions` con temperatura (`temp_c_before/after/max`), `throttled_before/after`
(`vcgencmd get_throttled`), swap usado antes y después, y la plataforma. Fuera de una
Raspberry Pi las lecturas que no existen (temperatura, `throttled`) quedan en `null`, nunca
en `0`. `scripts/verify_benchmark_fix.py` marca como inválida una corrida con throttling
(`throttled` distinto de `"0x0"`), con swap que subió más de 50 MB, o con `temp_c_max` ≥ 80 °C.

## Notas para hardware embebido

- El benchmark corre por defecto con `--device cpu` para aproximar las condiciones
  de una Raspberry Pi 4 (sin GPU). Usa `--device cuda` únicamente para desarrollo
  rápido en una PC con GPU NVIDIA.
- Las gráficas incluyen una línea de referencia en **15 FPS** (mínimo razonable para
  seguimiento de vehículos en tiempo real). La memoria se grafica como pico de GPU (en
  CUDA) o RSS del proceso (en CPU), **sin** línea de 512 MB: el RSS incluye el intérprete
  y las bibliotecas, y el consumo del equipo de desarrollo no es extrapolable a la
  plataforma embebida. La tabla de consola sí marca con `[!]` los modelos que superan
  512 MB, solo como referencia gruesa.
- Para desplegar en una Raspberry Pi 4:
  1. Instala Python 3.9+ y `pip install -r requirements.txt` (usa la versión CPU
     de PyTorch; no existen builds CUDA para RPi4).
  2. Considera usar modelos exportados a formato **NCNN** o **ONNX** vía
     `model.export(format="ncnn")` de Ultralytics para mayor velocidad en ARM.
  3. Los resultados de este benchmark en PC (CPU) sirven como referencia relativa
     entre modelos, no como predicción exacta del FPS en la RPi4 — se recomienda
     repetir el benchmark directamente en el hardware objetivo antes de la
     integración final.
