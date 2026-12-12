# SpeedEstimation-YOLO

Estimación de velocidad de vehículos a partir del video de una cámara fija, pensada para correr en una Raspberry Pi 4. Es parte del Trabajo Final de Graduación de Ingeniería en Computadores del TEC (Costa Rica).

El flujo completo tiene cuatro etapas, cada una con su script:

1. **Detección**: YOLO (Ultralytics) encuentra los vehículos en cada cuadro.
2. **Seguimiento**: ByteTrack o BoTSORT le asignan un ID estable a cada vehículo.
3. **Calibración**: una homografía convierte píxeles del plano de la calzada a metros.
4. **Velocidad**: se ajusta la posición en metros contra el tiempo y se obtiene km/h.

## Contenido

- [Estructura](#estructura)
- [Instalación](#instalación)
- [Flujo de trabajo](#flujo-de-trabajo)
- [Benchmark de detección](#benchmark-de-detección)
- [Vista previa](#vista-previa)
- [Región de interés (ROI)](#región-de-interés-roi)
- [Seguimiento](#seguimiento)
- [Calibración](#calibración)
- [Estimación de velocidad](#estimación-de-velocidad)
- [Modelos exportados y recorte de ROI](#modelos-exportados-y-recorte-de-roi)
- [Verificación de las mediciones](#verificación-de-las-mediciones)
- [Raspberry Pi](#raspberry-pi)
- [Pruebas](#pruebas)

## Estructura

```
SpeedEstimation-YOLO/
├── config/
│   ├── config.yaml                  configuración general
│   ├── trackers/                    parámetros de ByteTrack y BoTSORT
│   ├── points.csv                   puntos de calibración
│   ├── points_example.csv           ejemplo del formato de puntos
│   └── speed_reference_example.csv  ejemplo del CSV de validación
├── data/videos/                     videos de prueba (.mp4)
├── models/                          pesos YOLO (se descargan solos) y modelos exportados
├── notebooks/                       análisis de los resultados del benchmark
├── results/                         benchmarks, plots, tracks, calibration, speed, preview
├── scripts/                         un script por etapa, más herramientas y pruebas
├── src/
│   ├── detection/                   detector, benchmark, vista previa, mapa de calor
│   ├── tracking/                    tracker, trayectorias, métricas de calidad
│   ├── calibration/                 homografía, selector gráfico, imagen aérea, reportes
│   ├── speed/                       estimadores, banco sintético, validación
│   └── utils/                       ROI, métricas del sistema, logging
└── requirements.txt
```

`results/` y los archivos específicos de cada sitio (`config/roi.json`, `config/calibration.json`) no se versionan.

## Instalación

```bash
python -m venv venv
source venv/bin/activate          # Linux/Mac
# venv\Scripts\activate           # Windows
```

PyTorch se instala aparte, antes que el resto de las dependencias. La versión de CUDA se revisa con `nvidia-smi`.

```bash
# GPU NVIDIA con CUDA 12.4 (para 12.1 u 11.8 cambiar cu124 por cu121 o cu118)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# Solo CPU
pip install torch torchvision torchaudio

pip install -r requirements.txt
python scripts/check_gpu.py        # verifica la instalación
```

## Flujo de trabajo

```bash
python scripts/run_benchmark.py --device cpu            # 1. comparar modelos de detección
python scripts/select_roi.py                            # 2. marcar la zona de interés (una vez por sitio)
python scripts/run_tracking_benchmark.py --models yolov8s --trackers bytetrack --roi   # 3. generar trayectorias
python scripts/calibrate.py                             # 4. calibrar píxeles a metros (una vez por sitio)
python scripts/estimate_speed.py                        # 5. velocidades
```

Los videos van en `data/videos/`. Si no se indica `--video`, los scripts usan el primer `.mp4` que encuentran ahí (en orden alfabético).

## Benchmark de detección

Corre cada modelo configurado sobre el mismo video y mide FPS, tiempo de inferencia, CPU, RAM y vehículos por cuadro. Cada modelo corre en un proceso aparte para que la RAM de uno no afecte la medición del siguiente.

```bash
python scripts/run_benchmark.py --device cpu
python scripts/run_benchmark.py --models yolov8n,yolo11n --max-frames 300 --device cuda
```

| Argumento | Descripción | Default |
|---|---|---|
| `--video` | Video de prueba | primer `.mp4` de `data/videos/` |
| `--config` | Archivo de configuración | `config/config.yaml` |
| `--models` | `model_id` separados por coma | todos los de `detection.models` |
| `--max-frames` | Cuadros a medir por modelo | `benchmark.max_frames` |
| `--device` | `cpu` o `cuda` | `benchmark.device` |
| `--roi` | Filtra las detecciones por la ROI | desactivado |
| `--roi-file` | Archivo de ROI a usar (por sí solo no activa la ROI, hace falta `--roi`) | `roi.file` |
| `--repeats` | Repite la corrida N veces y reporta la desviación del `fps_median` entre repeticiones | `1` |
| `--imgsz` | Tamaño de imagen para la inferencia | el de Ultralytics (640) |
| `--crop-roi` | Infiere solo sobre el recorte de la ROI; implica `--roi` | desactivado |

Los primeros `benchmark.warmup_frames` cuadros se procesan sin medir, para que la inicialización de CUDA no entre en los tiempos. Además de la media, el resumen trae la mediana, el percentil 95, la media recortada y la cantidad de cuadros atípicos (más de 10 veces la mediana).

### Modelos evaluados

| `model_id` | Descripción |
|---|---|
| `yolov8n` | YOLOv8 Nano, el más liviano |
| `yolov8s` | YOLOv8 Small |
| `yolov8m` | YOLOv8 Medium, el más preciso y el más pesado |
| `yolo11n` | YOLO11 Nano |
| `yolo11s` | YOLO11 Small |

Los pesos se descargan en `models/` la primera vez que se usa cada modelo.

### Resultados

Cada corrida escribe con un mismo timestamp `YYYYMMDD_HHMMSS`:

- `results/benchmarks/frame_data_{timestamp}.csv`: una fila por cuadro y modelo (tiempo, FPS, conteos por clase, confianza, CPU, RAM).
- `results/benchmarks/summary_{timestamp}.json`: resumen por modelo, con el video, la información del sistema y la configuración usada.
- `results/plots/benchmark_{timestamp}.png` y `fps_vs_ram_{timestamp}.png`: gráficas comparativas.
- `results/frames/{model_id}/`: cuadros anotados de muestra.
- `results/benchmark.log`: log de la corrida.

El notebook `notebooks/01_analisis_benchmark.ipynb` carga los resultados más recientes y genera `results/benchmarks/tabla_informe.csv`.

## Vista previa

Muestra el video con las cajas dibujadas, o lo exporta anotado, para revisar a simple vista cómo detecta o sigue un modelo. Los FPS que muestra incluyen el costo de dibujar y no son comparables con los del benchmark. Toda su salida va a `results/preview/`.

```bash
python scripts/preview_detection.py                                        # modelo por defecto
python scripts/preview_detection.py --model yolo11n --start-sec 30
python scripts/preview_detection.py --conf 0.25                            # umbral más bajo
python scripts/preview_detection.py --model yolov8n --compare yolov8m      # lado a lado
python scripts/preview_detection.py --roi                                  # con ROI
python scripts/preview_detection.py --track --tracker bytetrack            # con seguimiento
python scripts/preview_detection.py --track --speed                        # con velocidad aproximada
python scripts/preview_detection.py --model yolov8n --export --max-frames 600
```

| Argumento | Descripción | Default |
|---|---|---|
| `--video` | Video | primer `.mp4` |
| `--model` | `model_id` a usar | `preview.default_model` |
| `--compare` | Segundo `model_id` para vista lado a lado | ninguno |
| `--export` | Escribe un video en vez de abrir ventana | desactivado |
| `--output` | Ruta del video exportado | automática |
| `--codec` | Codec del exportado | `preview.export_codec` |
| `--conf` | Umbral de confianza | `detection.confidence_threshold` |
| `--device` | `cpu` o `cuda` | `benchmark.device` |
| `--start-sec` | Segundo donde empezar | `0` |
| `--max-frames` | Máximo de cuadros | video completo |
| `--fps` | Limita la velocidad de reproducción | `preview.playback_fps` |
| `--no-hud` | Arranca sin el panel de información | desactivado |
| `--roi`, `--roi-file` | Activa la ROI y elige su archivo | desactivado |
| `--track` | Modo seguimiento: IDs y estelas | desactivado |
| `--tracker` | `bytetrack` o `botsort` | `tracking.default_tracker` |
| `--compare-tracker` | Segundo tracker para vista lado a lado (requiere `--track`) | ninguno |
| `--trail`, `--no-trail` | Largo de la estela en cuadros, o arrancar sin estelas | `tracking.visualization.trail_length` |
| `--speed` | Velocidad en km/h junto a cada ID (requiere `--track` y una calibración) | desactivado |
| `--calibration` | `calibration.json` para `--speed` | `calibration.file` |

Teclas en modo ventana:

| Tecla | Acción |
|---|---|
| `espacio` | Pausa o reanuda |
| `q` / `ESC` | Salir |
| `s` | Guarda el cuadro actual en `results/preview/snapshots/` |
| `n` / `→` | En pausa, avanza un cuadro |
| `h` | Muestra u oculta el HUD |
| `b` | Muestra u oculta las cajas |
| `o` | Activa o desactiva el filtro de ROI |
| `+` / `-` | Sube o baja el límite de FPS en pasos de 5 |
| `r` | Reinicia el video |
| `t` / `i` / `c` | Estelas / IDs / color por ID o por clase (modo seguimiento) |
| `[` / `]` | Acorta o alarga la estela (modo seguimiento) |
| `v` | Muestra u oculta la velocidad |

Si el `.mp4` exportado sale vacío o corrupto, se prueba `--codec XVID --output resultado.avi`. Sin pantalla (por ejemplo por SSH en la Raspberry Pi) el script pasa solo a modo exportación.

## Región de interés (ROI)

La cámara casi siempre encuadra más que la vía que interesa: carril contrario, vehículos estacionados, una calle de fondo. La ROI es un polígono, marcado una vez por sitio, que delimita la zona válida. Se guarda en `config/roi.json` y se reutiliza en todas las corridas.

En modo `filter` (el default) la inferencia corre sobre el cuadro completo y después se descartan las detecciones cuyo punto de contacto con el suelo cae fuera del polígono. Eso limpia el conteo y las trayectorias, pero no acelera nada. Para reducir el cómputo existe el recorte de ROI (ver [Modelos exportados y recorte de ROI](#modelos-exportados-y-recorte-de-roi)).

`roi.mode` en `config.yaml` tiene tres valores, que usa la vista previa:

| Modo | Qué hace |
|---|---|
| `filter` | Infiere sobre el cuadro completo y filtra después. |
| `crop` | Recorta al rectángulo de la ROI antes de inferir. Los vehículos lejanos quedan relativamente más grandes. |
| `mask` | Pinta de negro lo que queda fuera del polígono. Suele empeorar las detecciones cerca del borde. Está para compararlo con los otros dos. |

La ROI supone que la cámara no se mueve. `select_roi.py --show` compara el cuadro actual contra el de referencia guardado y avisa si difieren demasiado.

```bash
python scripts/select_roi.py                                  # marcar con mapa de calor
python scripts/select_roi.py --video "data/videos/sitio_a_*.mp4" --samples 600
python scripts/select_roi.py --with-homography                # además, 4 puntos para calibración
python scripts/select_roi.py --show                           # revisar la ROI guardada
```

| Argumento | Descripción | Default |
|---|---|---|
| `--video` | Uno o varios videos (rutas o comodines) | todos los `.mp4` de `data/videos/` |
| `--output` | Dónde guardar el JSON | `roi.file` |
| `--no-heatmap` | Marcar sobre un cuadro limpio, sin mapa de calor | desactivado |
| `--frame-sec` | Segundo del cuadro de fondo | cuadro medio del primer video |
| `--sample-mode` | `uniform`, `middle` o `range` | `uniform` |
| `--samples` | Cuadros que se acumulan en el mapa de calor | `roi.heatmap.samples` |
| `--model` | Modelo para el mapa de calor | `roi.heatmap.model` |
| `--device` | `cpu` o `cuda` | del config |
| `--with-homography` | Pide también 4 puntos sobre el asfalto | desactivado |
| `--show` | Solo muestra la ROI guardada | desactivado |

Controles del marcado: clic izquierdo agrega un vértice; clic derecho o `z` borra el último; `c` borra todos; `t` enciende o apaga el mapa de calor; `Enter` cierra el polígono (mínimo 3 vértices, sin cruzarse); `q` o `ESC` sale sin guardar.

Las coordenadas se guardan normalizadas entre 0 y 1, no en píxeles, para que la misma ROI sirva si el video se procesa a otra resolución:

```json
{
  "version": 1,
  "created_at": "2026-09-10T14:32:07",
  "source_videos": ["data/videos/sitio_a_01.mp4"],
  "frame_size": [1920, 1080],
  "reference_frame_md5": "a3f1...",
  "roi_polygon": [[0.133, 0.352], [0.164, 0.352], [0.208, 0.930], [0.078, 0.930]],
  "homography_points": {"image_points": [], "world_points": null, "notes": ""}
}
```

`select_roi.py` necesita pantalla. En la Raspberry Pi se marca en otra máquina y se copia el `roi.json`.

## Seguimiento

Sin un ID estable no hay velocidad: la velocidad es el desplazamiento del mismo vehículo entre dos instantes. El seguimiento usa ByteTrack o BoTSORT, que ya vienen en Ultralytics, y produce un archivo de trayectorias por corrida en `results/tracks/`. Ese archivo es la entrada de la etapa de velocidad.

```bash
python scripts/run_tracking_benchmark.py                                   # 5 modelos x 2 trackers
python scripts/run_tracking_benchmark.py --models yolov8s --trackers bytetrack --roi
python scripts/run_tracking_benchmark.py --models yolov8n --max-frames 300 # prueba rápida
```

| Argumento | Descripción | Default |
|---|---|---|
| `--video` | Video | primer `.mp4` |
| `--models` | `model_id` separados por coma | todos |
| `--trackers` | Trackers a comparar | `bytetrack,botsort` |
| `--conf` | Umbral de confianza | del config |
| `--device` | `cpu` o `cuda` | del config |
| `--max-frames` | Limita los cuadros por corrida | video completo |
| `--fps` | Fuerza los FPS si el video los reporta mal | los del video |
| `--no-save-tracks` | No escribe los JSON de trayectorias | desactivado |
| `--roi` | Descarta, antes de crear ningún track, las detecciones fuera de la ROI | desactivado |
| `--roi-file` | Archivo de ROI; a diferencia de `run_benchmark.py`, por sí solo activa la ROI | `roi.file` |
| `--imgsz` | Tamaño de imagen para `track()` | el de Ultralytics (640) |
| `--crop-roi` | Sigue solo sobre el recorte de la ROI; implica `--roi` | desactivado |

Como en el benchmark de detección, hay calentamiento antes de medir. Después del calentamiento se reinicia el estado del tracker, para que los vehículos vistos durante el calentamiento no cuenten como IDs de la corrida.

### El tiempo

El tiempo de cada observación es siempre `t_video = frame_idx / source_fps`, nunca un reloj del sistema. En la Raspberry Pi el procesamiento va más lento que tiempo real (por ejemplo 8 FPS sobre un video de 30), y medir con el reloj de pared subestimaría todas las velocidades. La clase `TimeBase` (`src/tracking/track.py`) es el único lugar donde se calcula, y la etapa de velocidad lee `t_video` del JSON sin recalcularlo.

### ByteTrack y BoTSORT

| | ByteTrack | BoTSORT |
|---|---|---|
| Asociación | IoU y movimiento, dos pasadas por umbral de confianza | Igual, más compensación de movimiento de cámara |
| Re-identificación por apariencia | No | Opcional (`with_reid`, apagado) |
| Costo | Menor | Mayor, sobre todo con `with_reid` |
| Con cámara fija | Candidato natural | La compensación de cámara aporta poco y cuesta tiempo |

El benchmark de seguimiento compara ambos sobre el mismo video. Sus métricas de calidad (`src/tracking/quality.py`) son indicadores indirectos calculados sin anotaciones, útiles para comparar trackers entre sí pero no equivalentes a MOTA ni HOTA.

### Ajuste del tracker

Los parámetros están en `config/trackers/{bytetrack,botsort}.yaml`. Se revisan viendo el video con `--track`:

- Si un vehículo cambia de color a mitad de escena, hubo un cambio de ID.
- Si tras una oclusión (un poste, otro vehículo) arranca un ID nuevo, hay que subir `track_buffer`. Si dos vehículos terminan compartiendo un ID, hay que bajarlo.
- Si aparecen IDs nuevos sin vehículo nuevo, hay que subir `new_track_thresh`.

### Salidas

- `results/tracks/{modelo}_{tracker}_{video}.json`: trayectorias.
- `results/benchmarks/tracking_summary_{timestamp}.json` y `tracking_comparison_{timestamp}.csv`: resumen y tabla comparativa.
- `results/plots/tracking_tradeoff.png`: FPS contra `identity_instability`; la mejor combinación es la de arriba a la izquierda. `tracking_quality.png` y `tracking_fps_comparison.png` desglosan cada eje.

La tabla en consola incluye el overhead del seguimiento sobre la detección sola. Ver [Verificación de las mediciones](#verificación-de-las-mediciones).

### Formato del JSON de trayectorias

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
  "smoothing_window": 0,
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

`ground_point` es el centro del borde inferior de la caja, que aproxima dónde las llantas tocan el pavimento. Con `detection.unify_vehicle_classes: true` (el default) `class_name` es `vehiculo` para todos; el `class_id` original se conserva en cada observación.

## Calibración

La calibración calcula una homografía: la transformación que lleva los puntos del plano de la calzada, vistos en la imagen, a coordenadas en metros. No hace falta calibrar la cámara (focal, distorsión) porque no se reconstruye una escena en 3D; bastan 4 o más pares de puntos entre la imagen y el mundo.

La homografía solo vale para puntos sobre el asfalto. Un vehículo sobre una rampa o cualquier otro plano da metros sin sentido, y la matriz no tiene forma de avisarlo. Una calibración mala tampoco se nota a simple vista: las velocidades salen razonables pero todas desviadas por el mismo factor. Por eso el script reporta varias medidas de confiabilidad además de la matriz.

### Puntos de correspondencia

Cada punto es un píxel de la imagen de la cámara y su latitud y longitud.

- **Coordenadas**: clic derecho sobre el punto en Google Maps y copiar las coordenadas. Se necesitan 7 decimales (cada unidad de la séptima cifra es cerca de un centímetro). Con menos de 5 decimales el punto se rechaza, porque el error ya supera el metro.
- **Formato**: se acepta tal como lo entrega Google Maps, con coma o espacio como separador y con o sin el símbolo de grado (`9.8574123, -83.9112345`). Si el primer valor no puede ser una latitud (más de 90) pero el segundo sí, el selector supone que están invertidos y ofrece intercambiarlos.
- **Qué puntos**: marcas pintadas sobre el asfalto, como esquinas de cruces peatonales, extremos de líneas discontinuas o bordes de flechas. Conviene evitar bases de postes y esquinas de edificios: en una imagen satelital esos objetos altos aparecen con la base corrida y el punto marcado no corresponde al real.
- **Dónde**: repartidos por toda la zona de interés, cerca y lejos de la cámara, a izquierda y derecha. La homografía extrapola fuera de la zona que cubren los puntos, y esa extrapolación se degrada rápido.
- **Cuántos**: 6 u 8. Con exactamente 4 puntos el ajuste es exacto y el error de reproyección es cero sin importar qué tan mala sea la calibración (una homografía tiene 8 grados de libertad y 4 puntos dan 8 ecuaciones). Desde el quinto punto se puede hacer validación cruzada, que es la medida que realmente dice si la calibración generaliza.

### Cómo se marcan

`scripts/calibrate.py` abre un selector gráfico (Tkinter): clic sobre la imagen de la cámara y pegar o escribir las coordenadas en el campo de texto. También se puede trabajar desde un CSV sin abrir ventana, que es la forma reproducible y la única que sirve en equipos sin pantalla.

Con `--fetch-aerial` el selector agrega una pestaña con una imagen aérea (MapTiler) donde un clic calcula la latitud y la longitud. La llave va en la variable de entorno `MAPTILER_KEY`, nunca en el repositorio. La imagen se descarga una vez y queda en disco; sin llave la pestaña no aparece y el campo de texto sigue funcionando.

El cálculo de la homografía lee solo el archivo de puntos. No necesita red, llave ni interfaz gráfica.

```bash
export MAPTILER_KEY=...
python scripts/calibrate.py --fetch-aerial --center 9.8574,-83.9112 --zoom 20   # con pestaña aérea
python scripts/calibrate.py                                                     # solo cámara
python scripts/calibrate.py --points config/points.csv                          # reabrir con puntos cargados
python scripts/calibrate.py --points config/points.csv --no-gui                 # desde CSV, sin ventana
python scripts/calibrate.py --verify                                            # medir una distancia conocida
python scripts/calibrate.py --show                                              # ver los reportes guardados
```

| Argumento | Descripción | Default |
|---|---|---|
| `--video` | Video del que se toma el cuadro de referencia | primer `.mp4` |
| `--frame-sec` | Segundo del cuadro de referencia | cuadro medio |
| `--points` | CSV de puntos. Sin `--no-gui` abre el selector con esos puntos cargados | ninguno |
| `--no-gui` | Usa el CSV directamente, sin ventana (requiere `--points`) | desactivado |
| `--aerial` | Imagen aérea ya descargada (con su `.meta.json`) | ninguna |
| `--fetch-aerial` | Descarga la imagen aérea de MapTiler | desactivado |
| `--center` | `lat,lon` del centro de la descarga | ninguno |
| `--zoom` | Zoom de la descarga | `20` |
| `--method` | `least_squares` o `ransac` (el umbral de `ransac` es en metros) | `calibration.fit_method` |
| `--output` | Dónde guardar el JSON | `calibration.file` |
| `--verify` | Verifica una calibración existente | desactivado |
| `--show` | Muestra la calibración guardada y sus reportes | desactivado |

Controles del selector:

| Entrada | Acción |
|---|---|
| Clic izquierdo sobre la imagen | Marca el punto pendiente (o lo reubica); el foco pasa al campo de coordenadas |
| Rueda del mouse | Acerca o aleja alrededor del cursor |
| Botón derecho o rueda presionada, arrastrando | Desplaza la vista |
| `f` | Ajusta la imagen completa a la ventana |
| `Ctrl+V` / botón "Pegar" | Pega el portapapeles en el campo |
| `Enter` en el campo | Confirma el punto |
| `Ctrl+Z` | Deshace el último punto agregado |
| `Supr` | Borra el punto seleccionado de la lista |
| `Ctrl+S` | Guarda y sale |
| `Escape` / cerrar la ventana | Sale (pide confirmación si hay puntos sin guardar) |

Con la pestaña aérea se hace clic primero en la cámara y luego, en la pestaña "Aérea", sobre el mismo punto: el campo de coordenadas se llena solo.

El panel "Calidad" se recalcula con cada cambio y muestra, con colores según `calibration.thresholds`, el error de reproyección (desde el cuarto punto), la validación cruzada (desde el quinto) y la cobertura del casco convexo. El punto con mayor residuo se resalta; casi siempre es un decimal mal copiado o una esquina mal identificada. Después de cada punto se guarda un borrador en `points.draft.csv`, que se ofrece recuperar si el programa se cierra mal.

En `--verify`, dos clics sobre la cámara miden la distancia métrica entre ambos puntos; `c` reinicia el par y `q` sale.

En Linux, Tkinter a veces se instala aparte (`sudo apt install python3-tk`). Si falta, o no hay pantalla, `calibrate.py` lo avisa y propone usar `--points archivo.csv --no-gui`.

### Formatos

`config/points.csv` (ejemplo en `config/points_example.csv`):

```
label,px,py,lat,lon,note
A,820,410,9.8574123,-83.9112345,esquina NE del cruce peatonal
B,1100,415,9.8574087,-83.9111890,esquina NO del cruce peatonal
```

`config/calibration.json`:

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
     "world_m": [0.0, 0.0], "residual_m": 0.08, "used_in_fit": true, "note": ""}
  ],
  "homography": [["...", "...", "..."]],
  "homography_inv": [["...", "...", "..."]],
  "quality": {"reprojection_mean_m": 0.11, "leave_one_out": {"mean_m": 0.19}},
  "scale": {"min_cm_per_px": 2.4, "max_cm_per_px": 26.8, "at_centroid_cm_per_px": 7.1}
}
```

### Reportes

Se guardan en `results/calibration/`:

- `birdseye.png`: el cuadro rectificado al plano en metros, con una rejilla de un metro. Si la calibración es buena, los bordes de la calle salen rectos y paralelos y el ancho del carril no cambia con la distancia. Si convergen o se curvan, la calibración está mal.
- `scale_map.png`: centímetros por píxel en cada zona. Muestra dónde la escala es confiable (dentro del casco convexo de los puntos) y dónde es extrapolación.
- `residuals.png`: error de cada punto.

### Diagnóstico

| Síntoma | Causa probable | Qué hacer |
|---|---|---|
| Reproyección baja, validación cruzada alta | Sobreajuste: los puntos no generalizan | Revisar cómo están repartidos los puntos |
| Un punto con residuo muy superior al resto | Decimal mal copiado o esquina mal emparejada | Revisar ese punto (el reporte lo marca como `worst_point_label`) |
| Todos los residuos altos y parecidos | Puntos fuera del plano de la calzada o coordenadas mal construidas | Revisar que todos estén sobre el asfalto |
| Vista cenital con bordes que convergen, aunque los residuos sean bajos | Puntos mal repartidos en profundidad | Volver a marcar con puntos a distintas distancias |
| Escala sobre el umbral en la zona de medición | Esa franja no sirve para medir velocidad | Acercar la zona de medición o la cámara |

### Lo que usa la etapa de velocidad

`CalibratedPlane` (en `src/calibration/homography.py`) expone `to_world()` y `to_pixel()` (conversión píxel ↔ metro), `scale_at(px, py)` (metros por píxel en un punto), `frame_size` y `quality`, y `check_frame(frame)`, que avisa si el cuadro actual ya no coincide con el de referencia (la cámara pudo moverse).

## Estimación de velocidad

Convierte las trayectorias de `results/tracks/*.json` a km/h usando la homografía de `config/calibration.json`. No toca la cámara ni YOLO: solo analiza trayectorias.

```bash
python scripts/estimate_speed.py --self-test                    # banco sintético, no requiere calibración
python scripts/estimate_speed.py                                # usa las trayectorias más recientes
python scripts/estimate_speed.py --tracks results/tracks/yolov8s_bytetrack_sitio_a_01.json
python scripts/estimate_speed.py --all-estimators               # compara los tres estimadores
python scripts/estimate_speed.py --validate config/speed_reference.csv
```

| Argumento | Descripción | Default |
|---|---|---|
| `--tracks` | Archivo de trayectorias | el más reciente de `results/tracks/` |
| `--calibration` | `calibration.json` | `calibration.file` |
| `--estimator` | `window`, `endpoint` o `cumulative` | `speed.estimator` |
| `--window` | Ancho de la ventana en segundos | `speed.window_s` |
| `--output` | Prefijo de los archivos de salida | automático en `results/speed/` |
| `--validate` | CSV de referencia, activa la validación | ninguno |
| `--self-test` | Corre el banco sintético | desactivado |
| `--all-estimators` | Calcula los tres estimadores y genera la comparación | desactivado |
| `--min-speed` | Velocidad mínima para considerar un track en movimiento | `speed.filters.min_speed_kmh` |
| `--force` | Continúa aunque la calibración esté bajo el umbral de calidad (la advertencia queda escrita en la salida) | desactivado |

Si la calibración no cumple los umbrales de `calibration.thresholds`, el script se detiene salvo que se pase `--force`.

### Estimadores

- **`window`** (default): para cada instante ajusta por mínimos cuadrados `x(t)` e `y(t)` sobre una ventana de tiempo centrada en él; la velocidad es la magnitud del vector de pendientes. El ruido de media cero se cancela en el ajuste.
- **`endpoint`**: distancia entre el primer y el último punto dividida por el tiempo. Supone velocidad constante.
- **`cumulative`**: suma las distancias entre puntos consecutivos. Queda sesgado hacia arriba, porque cada perturbación del punto de contacto agrega recorrido y nunca lo quita; un vehículo quieto con ruido parece moverse. Está para compararlo con `window`, no para usarlo.

El suavizado se hace en metros y no en píxeles: una ventana fija en píxeles equivale a muy pocos centímetros cerca de la cámara y a decímetros lejos. Si el seguimiento ya suavizó en píxeles, conviene dejar `tracking.smoothing_window` en `0` al generar las trayectorias, para no suavizar dos veces.

### Filtros

Antes de ajustar, cada track pasa por estos filtros (`speed.filters` en `config.yaml`). Lo que descartan queda registrado en `quality_flags`:

- **Zona calibrada** (`fuera_zona_calibrada:N`): se descartan los puntos fuera del casco convexo de los puntos de calibración más `hull_margin_m`, porque ahí la homografía extrapola.
- **Escala** (`escala_excesiva:N`): se descartan los puntos donde la escala supera `max_scale_cm_per_px`.
- **Saltos imposibles** (`salto_imposible:N`, `id_switch_suspected`): un salto entre cuadros consecutivos que implique más de `max_plausible_kmh` casi siempre es un cambio de ID, típicamente en una oclusión. Con `speed.trim_on_jump: true` (el default) cada salto parte la trayectoria y se conserva solo el segmento de mayor duración (`segmento_recortado:K` indica cuántas observaciones se descartaron). Con `false` solo se descarta el punto de llegada del salto.

El track se rechaza si después de filtrar quedan menos de `min_observations` observaciones, o si recorre menos de `min_distance_m`; el motivo queda en `rejection_reason`.

### Banco sintético

`--self-test` no usa la calibración real. Construye una homografía a partir de parámetros explícitos de cámara (altura, inclinación, focal) y genera trayectorias con velocidad conocida, en dos geometrías: longitudinal (la cámara mira a lo largo de la vía, con escala muy desigual) y transversal (perpendicular a la vía, con escala pareja). Sirve para separar cuánto error pone el estimador de cuánto ponen la calibración y el seguimiento. Agrega con la mediana y no con el promedio, porque cerca del horizonte la escala crece sin cota y unas pocas repeticiones con error enorme dominarían el promedio.

### Validación

`--validate` compara las velocidades estimadas contra mediciones de referencia, en un CSV como `config/speed_reference_example.csv`:

```csv
video,track_id,speed_ref_kmh,method,baseline_m,frame_in,frame_out,notes
sitio_a_01.mp4,7,42.3,manual_baseline,22.4,318,375,"sedán gris"
```

`method` distingue el origen de la referencia (`manual_baseline`, `gps`, `radar`) para analizarlas por separado. Genera gráficas de dispersión, Bland-Altman y error contra distancia. Cómo leer el resultado:

- Sesgo grande con poca dispersión: error de escala en la calibración. Se corrige revisando las coordenadas del mundo, no el estimador.
- Sesgo cercano a cero con dispersión grande: ruido de detección y seguimiento. Ayudan una ventana más larga, más suavizado o limitar la zona de medición.
- Ambos grandes: revisar primero la calibración.
- Si pocos tracks se emparejan con la referencia, es un resultado en sí: el seguimiento perdió vehículos que a simple vista sí se ven.

### Velocidad en la vista previa

`preview_detection.py --track --speed` muestra un km/h aproximado junto a cada ID. Usa un ajuste hacia atrás (en vivo no hay observaciones futuras) y no aplica los filtros anteriores, así que el valor de un track recién aparecido tarda una fracción de segundo en estabilizarse. Para la cifra del informe se usa siempre `estimate_speed.py`. Si la resolución del video no coincide con la de la calibración, falla con un error en vez de mostrar números con otra escala.

### Limitaciones

- El punto de contacto aproxima dónde tocan las llantas y se corre según el ángulo de visión, sobre todo en vehículos altos o vistos de perfil.
- La homografía solo vale sobre el plano de la calzada.
- La precisión baja con la distancia a la cámara, por el cambio de escala.
- La geometría de la instalación (altura, ángulo, orientación respecto a la vía) pone un piso de error que el software no puede bajar. El banco sintético lo cuantifica.

### Diagnóstico

| Patrón | Qué revisar |
|---|---|
| Muchos tracks descartados por "fuera de zona calibrada" | Los puntos de calibración no cubren la vía; marcar más, mejor repartidos |
| Velocidades sistemáticamente altas o bajas | Escala de la calibración |
| Dispersión alta con sesgo nulo | Ruido del seguimiento; más suavizado o ventana más ancha |
| Picos aislados en el perfil de velocidad | Cambios de ID o suavizado insuficiente |
| `r_squared` bajo en general | Mala calibración, o vehículos que de verdad aceleran, frenan o giran |

## Modelos exportados y recorte de ROI

Dos formas de reducir el costo de inferencia en la Raspberry Pi. Ninguna está activa por defecto.

### Modelos exportados (NCNN u ONNX)

La forma de entrada de un modelo exportado es fija, y Ultralytics siempre usa la que tiene el export (un `imgsz` pasado después a `predict()` o `track()` se ignora). Un `.pt`, en cambio, ajusta la forma a cada entrada: un cuadro de 1024×576 se procesa a 384×640 y el recorte de ROI de 801×199 a 160×640. Por eso el export hay que hacerlo con la forma real de lo que se va a inferir:

```bash
python scripts/export_models.py --models yolov8n,yolov8s --imgsz 384,640             # cuadro completo
python scripts/export_models.py --models yolov8n,yolov8s --imgsz 160,640 --tag crop  # recorte de ROI

python scripts/run_benchmark.py --models yolov8n_ncnn --device cpu --roi
python scripts/run_benchmark.py --models yolov8n_ncnn_crop --device cpu --crop-roi
```

Con el default cuadrado de 640×640, el modelo recibe un 44 % de relleno gris con el cuadro completo y un 75 % con el recorte, y detecta distinto. En 100 cuadros con `yolov8n` salieron 4.09 detecciones por cuadro contra 3.59 del `.pt`: 67 detecciones marginales de más, con confianza mediana 0.43, apenas sobre el umbral de 0.40. Con el export a 384×640 las detecciones son idénticas a las del `.pt` (IoU 1.000, diferencia de confianza 0.000). Sobre el video completo (3211 cuadros, `yolov8s`, ByteTrack, ROI), el export a 384×640 reproduce los tracks del `.pt` (12 tracks, mismas velocidades) y el de 160×640 hace lo mismo con el recorte.

- El export queda junto a los pesos en `models/`: un directorio en NCNN, un archivo en ONNX. Con `--tag crop` el directorio se llama `yolov8s_crop_ncnn_model`; el tag va antes de `_ncnn_model` porque Ultralytics reconoce el formato por esa subcadena. Cada export trae un `export_info.json` con las versiones de `ultralytics`, `ncnn`, `pnnx` y `torch`.
- NCNN necesita `pip install ncnn`. Ultralytics instala `pnnx` por su cuenta la primera vez.
- Los modelos exportados se declaran en `detection.exported_models` de `config.yaml` y solo corren si se piden por su `id` con `--models`.
- `parameters_M` queda en `null` en un modelo exportado, porque no hay un módulo de PyTorch que contar.
- El detector y el tracker avisan una vez si la forma fija del export no es la que un `.pt` usaría para la entrada real, y el resumen guarda `model_input_shape`.
- NCNN está optimizado para ARM. En una PC x86 puede salir más lento que el `.pt` (con `yolov8s` en CPU, 83 ms contra 66 ms por cuadro), así que la comparación de velocidad que importa es la de la Pi.

Para comprobar que un export o el recorte ven lo mismo que el `.pt`, se generan los tracks de ambas configuraciones sobre el mismo video y se comparan:

```bash
python scripts/compare_tracks.py results/tracks/referencia.json results/tracks/candidato.json --speeds
```

Mide el IoU de las cajas cuadro a cuadro, empareja los tracks y compara las velocidades de cada vehículo.

### Recorte de ROI

Con `--crop-roi` (o `roi.crop_inference: true`) el modelo procesa solo el rectángulo que envuelve a la ROI más unos márgenes, no el cuadro completo. Los márgenes (`roi.crop_margin_top_px`, `crop_margin_side_px`, `crop_margin_bottom_px`) dejan lugar a que los vehículos sobresalen hacia arriba de la calzada y a que uno que entra a la ROI tiene media carrocería afuera. En el video de prueba el recorte es el 27 % del cuadro.

A las cajas se les suma el desplazamiento del recorte antes de cualquier otra cosa (filtro de ROI, punto de contacto, seguimiento, JSON de tracks), así que todo lo posterior recibe coordenadas del cuadro completo. Requiere una ROI activa. El resumen guarda `crop_inference`, `crop_rect` y `crop_area_ratio`. En CPU con `yolov8n`, el recorte bajó la latencia de 32.8 a 21.1 ms por cuadro. Con un modelo exportado se usa el export hecho para esa forma (`--imgsz 160,640`).

## Verificación de las mediciones

`scripts/verify_benchmark_fix.py` revisa un resumen de benchmark (el más reciente de `results/benchmarks/`, o el que se indique con `--summary`) y marca las corridas cuyos tiempos no son confiables. Distingue por sí solo si es de detección o de seguimiento.

```bash
python scripts/verify_benchmark_fix.py
python scripts/verify_benchmark_fix.py --summary results/benchmarks/tracking_summary_20261012_174859.json
```

Comprobaciones que invalidan la corrida:

- `1000 / mediana_ms` debe coincidir con `fps_median` (diferencia menor a 1).
- Sin cuadros atípicos (más de 10 veces la mediana).
- Condiciones de medición: `throttled` distinto de `"0x0"`, swap que subió más de 50 MB, o temperatura máxima de 80 °C o más.
- En seguimiento, el overhead no puede ser menor que -1.0 ms, y el baseline de detección debe coincidir en dispositivo, recorte y número de cuadros medidos.

Comprobaciones que solo avisan: desviación mayor a 3 veces la mediana, overhead entre -1.0 y 0 ms, y, en detección, que un modelo más grande salga más rápido que uno más chico de su familia.

El overhead de seguimiento es una resta entre dos tiempos y solo significa algo si ambos miden lo mismo. Por eso el baseline se elige por combinación, después de medir, entre los resúmenes de detección con el mismo modelo, dispositivo, estado de recorte y número de cuadros. Si no hay uno comparable, el overhead queda en `null` y la advertencia dice qué faltó y qué comando lo genera. El umbral de -1.0 ms existe porque en GPU el overhead real es de 0.2 a 0.5 ms, dentro del ruido entre corridas.

Cada resumen incluye un bloque `measurement_conditions` con la temperatura (`temp_c_before`, `temp_c_after`, `temp_c_max`), `throttled_before` y `throttled_after` (`vcgencmd get_throttled`), el swap antes y después, y datos de la plataforma. Fuera de una Raspberry Pi, lo que no se puede leer (temperatura, `throttled`) queda en `null`, nunca en `0`.

## Raspberry Pi

- El benchmark corre por defecto en CPU para aproximar la Pi, que no tiene GPU. `--device cuda` sirve solo para desarrollo rápido en una PC con GPU NVIDIA.
- Las gráficas llevan una línea de referencia en 15 FPS. La memoria se grafica como pico de GPU (en CUDA) o RSS del proceso (en CPU), sin límite de RAM: el RSS incluye el intérprete y las bibliotecas, y el consumo de la PC de desarrollo no se extrapola a la Pi. En la tabla de consola, `[!]` marca los modelos que pasan de 512 MB, solo como referencia.
- Instalación en la Pi: Python 3.9 o superior y `pip install -r requirements.txt`, con la versión de PyTorch para CPU (no hay builds de CUDA para la RPi4).
- `select_roi.py` y el selector de `calibrate.py` necesitan pantalla. Se usan en otra máquina y se copian `roi.json` y `calibration.json` a la Pi; para la calibración también sirve `--points archivo.csv --no-gui`.
- Los resultados del benchmark en PC sirven como comparación relativa entre modelos, no como predicción del FPS en la Pi. Conviene repetirlo en el hardware final.

## Pruebas

No hay pytest: cada prueba es un script que imprime ✓ o ✗ por caso y sale con código de error si algo falla.

```bash
python scripts/test_trim_on_jump.py            # recorte de la trayectoria ante saltos imposibles
python scripts/test_crop_inference_offset.py   # cajas del recorte de vuelta al cuadro completo
python scripts/test_export_info.py             # forma de entrada de los exports
python scripts/test_measurement_conditions.py  # reglas de validez de las mediciones
python scripts/test_tracking_baseline.py       # reglas del overhead y selección del baseline
```
