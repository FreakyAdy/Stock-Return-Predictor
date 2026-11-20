"""Low-rate host resource sampling for the observer dashboard."""

from __future__ import annotations

import logging
import threading

import psutil

from srp.events.bus import EventEmitter

logger = logging.getLogger(__name__)


class ResourceSampler:
    """Emit bounded CPU/RAM/GPU samples without entering research calculations."""

    def __init__(self, events: EventEmitter, interval_seconds: float = 1.0) -> None:
        if interval_seconds < 0.25:
            raise ValueError("resource sample interval must be at least 250 ms")
        self.events = events
        self.interval_seconds = interval_seconds
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._sample, name="srp-resource-sampler", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _sample(self) -> None:
        process = psutil.Process()
        psutil.cpu_percent(interval=None)
        nvml = None
        gpu_device = None
        try:
            import pynvml as nvml_module

            nvml_module.nvmlInit()
            nvml = nvml_module
            gpu_device = nvml.nvmlDeviceGetHandleByIndex(0)
        except (ImportError, OSError, RuntimeError):
            nvml = None
        while not self._stop.wait(self.interval_seconds):
            memory = process.memory_info().rss / (1024 * 1024)
            payload: dict[str, float | None] = {
                "cpu_percent": float(psutil.cpu_percent(interval=None)),
                "memory_percent": float(psutil.virtual_memory().percent),
                "memory_used_mb": float(memory),
                "gpu_percent": None,
                "gpu_memory_used_mb": None,
            }
            try:
                if nvml is not None and gpu_device is not None:
                    utilization = nvml.nvmlDeviceGetUtilizationRates(gpu_device)
                    gpu_memory = nvml.nvmlDeviceGetMemoryInfo(gpu_device)
                    payload["gpu_percent"] = float(utilization.gpu)
                    payload["gpu_memory_used_mb"] = float(gpu_memory.used / (1024 * 1024))
            except (OSError, RuntimeError):
                nvml = None
            self.events.emit("resource_sample", payload, stage="resources", critical=False)
        if nvml is not None:
            try:
                nvml.nvmlShutdown()
            except (OSError, RuntimeError) as exc:
                logger.debug("GPU resource sampler shutdown failed: %s", exc)
