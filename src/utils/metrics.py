"""
Utilidades para medir el consumo de recursos del sistema durante el benchmark.
"""
import logging
import platform
import subprocess
import sys
import threading
import time
from typing import Optional

import psutil

logger = logging.getLogger(__name__)

_THERMAL_ZONE_PATH = "/sys/class/thermal/thermal_zone0/temp"


def get_gpu_info():
    """
    Información de GPU/CUDA disponible en este equipo, para declarar las
    condiciones exactas de medición en el encabezado de la corrida y en el
    JSON de resumen.

    Importa `torch` de forma perezosa y protegida: si no está instalado o
    falla, degrada a valores `None` sin lanzar excepción.

    Retorna:
        dict: {
            "cuda_available": bool,
            "gpu_name": str | None,
            "torch_version": str | None,
            "cuda_version": str | None,
        }
    """
    info = {"cuda_available": False, "gpu_name": None, "torch_version": None, "cuda_version": None}
    try:
        import torch
        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["cuda_version"] = torch.version.cuda
    except Exception as exc:
        logger.warning("No se pudo obtener información de GPU/CUDA: %s", exc)
    return info


class SystemMetrics:
    """
    Mide el consumo de CPU y RAM del proceso actual durante el benchmark.

    Utiliza `psutil` para obtener el porcentaje de uso de CPU y la memoria
    RAM consumida por el proceso en ejecución. Está pensada para usarse
    dentro de bucles de alto rendimiento (un frame de video por iteración)
    sin introducir overhead significativo.
    """

    def __init__(self):
        """
        Inicializa el objeto y crea el handle al proceso actual.

        No realiza mediciones todavía; para eso debe llamarse a `start()`.

        Retorna:
            None
        """
        self._process = None
        try:
            self._process = psutil.Process()
            # Llamada "en vacío": psutil.cpu_percent necesita una primera
            # invocación de referencia antes de que los valores siguientes
            # sean significativos.
            self._process.cpu_percent(interval=None)
        except Exception as exc:
            logger.warning("No se pudo inicializar psutil.Process(): %s", exc)
            self._process = None

    def start(self):
        """
        Marca el inicio de una sesión de medición.

        Reinicia la referencia interna de `cpu_percent` para que las
        siguientes llamadas a `measure()` reflejen el consumo desde este
        punto en adelante.

        Retorna:
            None
        """
        self._start_time = time.time()
        if self._process is not None:
            try:
                self._process.cpu_percent(interval=None)
            except Exception as exc:
                logger.warning("No se pudo reiniciar la medición de CPU: %s", exc)

    def measure(self):
        """
        Toma una medición instantánea de CPU, RAM y (si hay CUDA) memoria de
        GPU del proceso actual.

        Retorna:
            dict: {
                "cpu_percent": float,  # % de CPU usado por el proceso
                "ram_mb": float,       # RAM usada por el proceso, en MB
                "ram_percent": float,  # % de la RAM total del sistema
                "gpu_mem_allocated_mb": float | None,  # None si no hay CUDA
                "gpu_mem_peak_mb": float | None,       # None si no hay CUDA
            }
            Si psutil falla, retorna valores en 0.0/None en lugar de lanzar
            una excepción, para no interrumpir el benchmark en curso.
        """
        gpu_allocated_mb, gpu_peak_mb = self._measure_gpu()

        if self._process is None:
            return {
                "cpu_percent": 0.0, "ram_mb": 0.0, "ram_percent": 0.0,
                "gpu_mem_allocated_mb": gpu_allocated_mb, "gpu_mem_peak_mb": gpu_peak_mb,
            }

        try:
            cpu_percent = self._process.cpu_percent(interval=None)
            ram_mb = self._process.memory_info().rss / (1024 ** 2)
            ram_percent = self._process.memory_percent()
            return {
                "cpu_percent": float(cpu_percent),
                "ram_mb": float(ram_mb),
                "ram_percent": float(ram_percent),
                "gpu_mem_allocated_mb": gpu_allocated_mb,
                "gpu_mem_peak_mb": gpu_peak_mb,
            }
        except Exception as exc:
            logger.warning("Error midiendo métricas del sistema: %s", exc)
            return {
                "cpu_percent": 0.0, "ram_mb": 0.0, "ram_percent": 0.0,
                "gpu_mem_allocated_mb": gpu_allocated_mb, "gpu_mem_peak_mb": gpu_peak_mb,
            }

    def _measure_gpu(self):
        """
        Mide la memoria de GPU asignada actualmente y el pico acumulado
        desde el último `reset_gpu_peak()`, si hay CUDA disponible.

        Importa `torch` de forma perezosa y protegida.

        Retorna:
            tuple[float | None, float | None]: (memoria asignada en MB,
            pico en MB). Ambos `None` si no hay CUDA disponible o `torch`
            no está instalado.
        """
        try:
            import torch
            if not torch.cuda.is_available():
                return None, None
            allocated_mb = torch.cuda.memory_allocated() / (1024 ** 2)
            peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            return float(allocated_mb), float(peak_mb)
        except Exception as exc:
            logger.warning("Error midiendo memoria de GPU: %s", exc)
            return None, None

    def reset_gpu_peak(self):
        """
        Reinicia el contador de memoria pico de GPU. Llamar antes de medir
        cada modelo, para que el pico reportado corresponda solo a la fase
        medida y no arrastre el de un modelo evaluado antes.

        No-op si no hay CUDA disponible o `torch` no está instalado.

        Retorna:
            None
        """
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception as exc:
            logger.warning("No se pudo reiniciar el pico de memoria de GPU: %s", exc)

    def get_system_info(self):
        """
        Obtiene información estática del sistema donde corre el benchmark,
        incluida la de GPU/CUDA/PyTorch (ver `get_gpu_info()`) — necesaria
        para que el JSON de resumen declare las condiciones exactas de
        medición.

        Retorna:
            dict: {
                "cpu_count": int,       # núcleos físicos disponibles
                "total_ram_gb": float,  # RAM total del sistema, en GB
                "platform": str,        # descripción del sistema operativo
                "python_version": str,  # versión de Python usada
                "cuda_available": bool,
                "gpu_name": str | None,
                "torch_version": str | None,
                "cuda_version": str | None,
            }
        """
        try:
            cpu_count = psutil.cpu_count(logical=False) or psutil.cpu_count(logical=True) or 1
            total_ram_gb = psutil.virtual_memory().total / (1024 ** 3)
            info = {
                "cpu_count": int(cpu_count),
                "total_ram_gb": round(float(total_ram_gb), 2),
                "platform": platform.platform(),
                "python_version": sys.version.split()[0],
            }
        except Exception as exc:
            logger.warning("Error obteniendo información del sistema: %s", exc)
            info = {
                "cpu_count": 0,
                "total_ram_gb": 0.0,
                "platform": "desconocido",
                "python_version": sys.version.split()[0],
            }

        info.update(get_gpu_info())
        return info


# ----------------------------------------------------------------------
# Instrumentación específica de la plataforma embebida (Raspberry Pi): ninguna
# de estas lecturas existe en un equipo de escritorio común (Windows, o Linux
# de escritorio sin el sensor de la Pi), así que todas degradan a `None` en
# vez de lanzar excepción o inventar un valor como 0 -- un 0 real diría
# "sin throttling"/"sin swap", que es una afirmación, no la ausencia de dato.
# ----------------------------------------------------------------------

def read_cpu_temp_c() -> Optional[float]:
    """
    Lee la temperatura del SoC desde `/sys/class/thermal/thermal_zone0/temp`
    (Raspberry Pi OS / Linux), que reporta miligrados centígrados.

    Retorna:
        float | None: temperatura en °C, o None si el archivo no existe o no
        se puede leer (p. ej. en Windows, o un Linux sin ese sensor).
    """
    try:
        with open(_THERMAL_ZONE_PATH, "r", encoding="utf-8") as f:
            millidegrees = int(f.read().strip())
        return millidegrees / 1000.0
    except (OSError, ValueError):
        return None


def read_throttled() -> Optional[str]:
    """
    Ejecuta `vcgencmd get_throttled` (Raspberry Pi OS) y retorna su salida
    cruda tal cual (p. ej. `"throttled=0x50005"`).

    Retorna:
        str | None: la salida de `vcgencmd`, o None si el comando no existe,
        no responde a tiempo, o falla (equipo que no es una Raspberry Pi).
    """
    try:
        result = subprocess.run(
            ["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2.0,
        )
        if result.returncode != 0:
            return None
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def read_swap_used_mb() -> Optional[float]:
    """
    Retorna:
        float | None: memoria swap en uso, en MB, vía `psutil.swap_memory()`.
        None si psutil falla.
    """
    try:
        return float(psutil.swap_memory().used) / (1024 ** 2)
    except Exception as exc:
        logger.warning("No se pudo leer el swap: %s", exc)
        return None


def snapshot_platform_info() -> dict:
    """
    Información estática de la plataforma de ejecución, para que cada
    corrida quede autocontenida y se pueda saber en qué hardware se midió
    sin tener que cruzar contra otro archivo.

    Retorna:
        dict: {
            "machine": str,              # platform.machine(), ej. "aarch64", "AMD64"
            "processor": str,            # platform.processor()
            "total_ram_gb": float | None,
            "cpu_count": int | None,
            "torch_version": str | None,
            "ultralytics_version": str | None,
            "ncnn_version": str | None,   # None si ncnn no está instalado
        }
    """
    info: dict = {
        "machine": platform.machine(),
        "processor": platform.processor(),
        "total_ram_gb": None,
        "cpu_count": None,
        "torch_version": None,
        "ultralytics_version": None,
        "ncnn_version": None,
    }
    try:
        info["total_ram_gb"] = round(psutil.virtual_memory().total / (1024 ** 3), 2)
        info["cpu_count"] = psutil.cpu_count(logical=False) or psutil.cpu_count(logical=True)
    except Exception as exc:
        logger.warning("No se pudo leer memoria/núcleos del sistema: %s", exc)
    try:
        import torch
        info["torch_version"] = torch.__version__
    except Exception:
        pass
    try:
        import ultralytics
        info["ultralytics_version"] = ultralytics.__version__
    except Exception:
        pass
    try:
        import ncnn
        info["ncnn_version"] = ncnn.__version__
    except Exception:
        pass
    return info


class TemperatureSampler:
    """
    Muestrea la temperatura del SoC en un hilo del sistema operativo aparte
    mientras dura la medición, para registrar el pico (`temp_c_max`) sin
    agregar latencia al bucle de cuadros: la lectura de
    `/sys/class/thermal` ocurre en su propio hilo, nunca entre dos cuadros
    medidos del bucle principal.

    Uso:
        sampler = TemperatureSampler()
        sampler.start()
        ...  # correr calentamiento + medición
        temp_c_max = sampler.stop()
    """

    def __init__(self, interval_s: float = 1.0) -> None:
        """
        Parámetros:
            interval_s (float): segundos entre lecturas consecutivas.

        Retorna:
            None
        """
        self.interval_s = interval_s
        self._max_temp: Optional[float] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _run(self) -> None:
        while not self._stop_event.is_set():
            temp = read_cpu_temp_c()
            if temp is not None and (self._max_temp is None or temp > self._max_temp):
                self._max_temp = temp
            self._stop_event.wait(self.interval_s)

    def start(self) -> None:
        """
        Arranca el muestreo en un hilo daemon (no bloquea el programa
        principal si queda vivo).

        Retorna:
            None
        """
        self._max_temp = None
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> Optional[float]:
        """
        Detiene el hilo de muestreo y espera a que termine.

        Retorna:
            float | None: la temperatura máxima registrada durante el
            muestreo, o None si nunca hubo una lectura válida (equipo sin
            el sensor, p. ej. fuera de una Raspberry Pi).
        """
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_s + 1.0)
        return self._max_temp
