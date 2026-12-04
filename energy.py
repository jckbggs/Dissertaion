"""GPU energy measurement (proposal Section 4.6).

Primary:   NVML cumulative energy counter (nvmlDeviceGetTotalEnergyConsumption, millijoules), read before and after
           the measured work, so no integration is needed.
Secondary: power sampled by a background thread and integrated with the trapezoid rule. Uses the instantaneous power
           field when the driver exposes it (NVML_FI_DEV_POWER_INSTANT), otherwise nvmlDeviceGetPowerUsage (which is a
           ~1 s moving average on some GPUs, so it lags short runs). CodeCarbon and Zeus read the same counter, so they
           are not independent checks and are not used here.
Idle:      idle power is measured before each session; idle-adjusted energy = E - P_idle * duration. A baseline's
           energy is never subtracted from another configuration.

Boundary: GPU only (no CPU, RAM, cooling or PSU losses).
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import List, Optional

import pynvml
import torch


def _try(fn, *a, default=None):
    try:
        return fn(*a)
    except Exception:
        return default


@dataclass
class Measurement:
    duration_s: float = 0.0
    energy_counter_J: Optional[float] = None      # primary
    energy_sampled_J: Optional[float] = None      # secondary (integrated power samples)
    n_power_samples: int = 0
    mean_sampled_power_W: Optional[float] = None
    start: dict = field(default_factory=dict)     # temperature, clocks, power at start
    end: dict = field(default_factory=dict)
    sm_clock_min_MHz: Optional[int] = None
    sm_clock_max_MHz: Optional[int] = None
    throttle_reasons_seen: int = 0                # OR of all clock-event/throttle bitmasks seen while sampling

    def idle_adjusted(self, idle_W: Optional[float]) -> Optional[float]:
        if self.energy_counter_J is None or idle_W is None:
            return None
        return self.energy_counter_J - idle_W * self.duration_s

    def as_dict(self) -> dict:
        return asdict(self)


class GpuEnergyMeter:
    def __init__(self, torch_device_index: int = 0, sample_interval_s: float = 0.02):
        pynvml.nvmlInit()
        self.handle = self._handle_for_torch_device(torch_device_index)
        self.sample_interval_s = sample_interval_s
        self.counter_supported = _try(pynvml.nvmlDeviceGetTotalEnergyConsumption, self.handle) is not None
        self.instant_power = self._instant_power_supported()
        self._throttle_fn = getattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons", None) or \
            getattr(pynvml, "nvmlDeviceGetCurrentClocksThrottleReasons", None)

    # device lookup
    @staticmethod
    def _handle_for_torch_device(idx: int):
        """NVML numbers GPUs physically and ignores CUDA_VISIBLE_DEVICES, so match by UUID."""
        try:
            uuid = str(torch.cuda.get_device_properties(idx).uuid)
            uuid = uuid if uuid.startswith("GPU-") else "GPU-" + uuid
            return pynvml.nvmlDeviceGetHandleByUUID(uuid)
        except Exception:
            return pynvml.nvmlDeviceGetHandleByIndex(idx)

    def _instant_power_supported(self) -> bool:
        fid = getattr(pynvml, "NVML_FI_DEV_POWER_INSTANT", None)
        if fid is None:
            return False
        r = _try(pynvml.nvmlDeviceGetFieldValues, self.handle, [fid])
        return bool(r) and r[0].nvmlReturn == 0 and r[0].value.uiVal > 0

    # raw readings
    def counter_mJ(self) -> Optional[int]:
        return _try(pynvml.nvmlDeviceGetTotalEnergyConsumption, self.handle) if self.counter_supported else None

    def power_W(self) -> Optional[float]:
        if self.instant_power:
            r = _try(pynvml.nvmlDeviceGetFieldValues, self.handle, [pynvml.NVML_FI_DEV_POWER_INSTANT])
            if r and r[0].nvmlReturn == 0:
                return r[0].value.uiVal / 1000.0
        p = _try(pynvml.nvmlDeviceGetPowerUsage, self.handle)
        return None if p is None else p / 1000.0

    def sm_clock(self) -> Optional[int]:
        return _try(pynvml.nvmlDeviceGetClockInfo, self.handle, pynvml.NVML_CLOCK_SM)

    def throttle(self) -> int:
        return (_try(self._throttle_fn, self.handle, default=0) or 0) if self._throttle_fn else 0

    def snapshot(self) -> dict:
        h = self.handle
        return {
            "temperature_C": _try(pynvml.nvmlDeviceGetTemperature, h, pynvml.NVML_TEMPERATURE_GPU),
            "sm_clock_MHz": self.sm_clock(),
            "mem_clock_MHz": _try(pynvml.nvmlDeviceGetClockInfo, h, pynvml.NVML_CLOCK_MEM),
            "power_W": self.power_W(),
            "pstate": _try(pynvml.nvmlDeviceGetPerformanceState, h),
            "throttle_reasons": self.throttle(),
        }

    def device_info(self) -> dict:
        h = self.handle

        def s(x):
            return x.decode() if isinstance(x, bytes) else x

        lim = _try(pynvml.nvmlDeviceGetPowerManagementLimit, h)
        mem = _try(pynvml.nvmlDeviceGetMemoryInfo, h)
        return {
            "name": s(_try(pynvml.nvmlDeviceGetName, h)),
            "uuid": s(_try(pynvml.nvmlDeviceGetUUID, h)),
            "driver": s(_try(pynvml.nvmlSystemGetDriverVersion)),
            "memory_total_GB": None if mem is None else round(mem.total / 1e9, 2),
            "power_limit_W": None if lim is None else lim / 1000.0,
            "max_sm_clock_MHz": _try(pynvml.nvmlDeviceGetMaxClockInfo, h, pynvml.NVML_CLOCK_SM),
            "max_mem_clock_MHz": _try(pynvml.nvmlDeviceGetMaxClockInfo, h, pynvml.NVML_CLOCK_MEM),
            "applications_sm_clock_MHz": _try(pynvml.nvmlDeviceGetApplicationsClock, h, pynvml.NVML_CLOCK_SM),
            "persistence_mode": _try(pynvml.nvmlDeviceGetPersistenceMode, h),
            "compute_mode": _try(pynvml.nvmlDeviceGetComputeMode, h),
            "energy_counter_supported": self.counter_supported,
            "instant_power_field_supported": self.instant_power,
            "power_sample_interval_s": self.sample_interval_s,
            "other_processes_on_gpu": len(_try(pynvml.nvmlDeviceGetComputeRunningProcesses, h, default=[]) or []),
        }

    # clock locking (needs root / admin; on a cluster ask for it or do it in the job prolog)
    def try_lock_clocks(self, sm_mhz: int) -> bool:
        try:
            pynvml.nvmlDeviceSetGpuLockedClocks(self.handle, sm_mhz, sm_mhz)
            return True
        except pynvml.NVMLError as e:
            print(f"[energy] could not lock SM clock at {sm_mhz} MHz ({e}); recording observed clocks instead")
            return False

    def try_reset_clocks(self) -> None:
        _try(pynvml.nvmlDeviceResetGpuLockedClocks, self.handle)

    # measurement
    @contextmanager
    def measure(self):
        """with meter.measure() as m: <GPU work>.  Synchronises CUDA on entry and exit."""
        m = Measurement()
        samples: List[tuple] = []
        clocks: List[int] = []
        throttles = [0]
        stop = threading.Event()

        def sampler():
            while not stop.is_set():
                p = self.power_W()
                if p is not None:
                    samples.append((time.perf_counter(), p))
                c = self.sm_clock()
                if c is not None:
                    clocks.append(c)
                throttles[0] |= self.throttle()
                stop.wait(self.sample_interval_s)

        torch.cuda.synchronize()
        m.start = self.snapshot()
        th = threading.Thread(target=sampler, daemon=True)
        th.start()
        e0 = self.counter_mJ()
        t0 = time.perf_counter()
        try:
            yield m
            torch.cuda.synchronize()
        finally:
            t1 = time.perf_counter()
            e1 = self.counter_mJ()
            stop.set()
            th.join()
            m.end = self.snapshot()
            m.duration_s = t1 - t0
            if e0 is not None and e1 is not None:
                m.energy_counter_J = (e1 - e0) / 1000.0
            m.n_power_samples = len(samples)
            if samples:
                m.energy_sampled_J = _integrate(samples, t0, t1)
                m.mean_sampled_power_W = m.energy_sampled_J / m.duration_s if m.duration_s > 0 else None
            if clocks:
                m.sm_clock_min_MHz, m.sm_clock_max_MHz = min(clocks), max(clocks)
            m.throttle_reasons_seen = throttles[0]

    def measure_idle(self, seconds: float = 60.0, settle_s: float = 20.0) -> dict:
        """Idle GPU power over `seconds` with nothing running (counter-based if available). Waits `settle_s` first,
        because the GPU stays in a high power state for a while after model loading or earlier work."""
        torch.cuda.synchronize()
        time.sleep(settle_s)
        with self.measure() as m:
            time.sleep(seconds)
        power = (m.energy_counter_J / m.duration_s) if m.energy_counter_J is not None else m.mean_sampled_power_W
        return {"idle_power_W": power, "idle_power_sampled_W": m.mean_sampled_power_W,
                "idle_seconds": m.duration_s, "settle_seconds": settle_s, "temperature_C": m.end.get("temperature_C"),
                "pstate": m.end.get("pstate")}


def _integrate(samples, t0, t1) -> float:
    """Trapezoid integral of (time, watts) samples over [t0, t1], holding the first/last value at the edges."""
    ts = [t0] + [t for t, _ in samples] + [t1]
    ps = [samples[0][1]] + [p for _, p in samples] + [samples[-1][1]]
    e = 0.0
    for i in range(1, len(ts)):
        dt = max(0.0, min(ts[i], t1) - max(ts[i - 1], t0))
        e += 0.5 * (ps[i] + ps[i - 1]) * dt
    return e


if __name__ == "__main__":
    # quick self-check: idle, then a matmul burst; counter and sampled energy should roughly agree
    import json
    meter = GpuEnergyMeter()
    print(json.dumps(meter.device_info(), indent=2))
    print("idle:", meter.measure_idle(5, settle_s=2))
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    with meter.measure() as m:
        for _ in range(400):
            a = (a @ a).clamp_(-1, 1)
    print({k: v for k, v in m.as_dict().items() if k not in ("start", "end")})
