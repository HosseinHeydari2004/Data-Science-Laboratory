"""Bounded caches and opt-in per-process telemetry."""

import json
import os
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import Future

from fastapi.responses import Response


class ByteCache:
    def __init__(self):
        self.capacity = max(0, int(os.getenv("LAB_CACHE_MB", "24"))) * 1024**2
        self.entries = OrderedDict()
        self.inflight = {}
        self.bytes = self.hits = self.misses = 0
        self.lock = threading.Lock()

    def get(self, key, build):
        with self.lock:
            if key in self.entries:
                self.hits += 1
                self.entries.move_to_end(key)
                return self.entries[key]
            pending = self.inflight.get(key)
            owner = pending is None
            if owner:
                self.misses += 1
                pending = self.inflight[key] = Future()
        if not owner:
            return pending.result()
        try:
            value = build()
            n = len(value) + 256  # Account for Python key and entry overhead.
            if n <= self.capacity:
                with self.lock:
                    while self.bytes + n > self.capacity or len(self.entries) >= 1024:
                        _, evicted = self.entries.popitem(last=False)
                        self.bytes -= len(evicted) + 256
                    self.entries[key] = value
                    self.bytes += n
            pending.set_result(value)
            return value
        except BaseException as error:
            pending.set_exception(error)
            raise
        finally:
            with self.lock:
                del self.inflight[key]

    def stats(self):
        with self.lock:
            return dict(
                bytes=self.bytes, capacity=self.capacity, entries=len(self.entries), hits=self.hits, misses=self.misses
            )


cache = ByteCache()


def cached_json(key, build):
    result = cache.get(
        key, lambda: json.dumps(build(), allow_nan=False, separators=(",", ":"), ensure_ascii=False).encode()
    )
    return Response(result, media_type="application/json")


def available_cores():
    try:
        count = len(os.sched_getaffinity(0))
    except AttributeError:
        count = os.cpu_count() or 1
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if quota != "max":
            count = min(count, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return count


def workers():
    return min(available_cores(), max(1, int(os.getenv("LAB_WORKERS", "1"))))


def threads():
    return min(max(1, available_cores() // workers()), max(1, int(os.getenv("LAB_THREADS", "1"))))


def constrain_threads():
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        os.environ[name] = str(threads())


monitoring = os.getenv("LAB_MONITORING", "0") == "1"
latencies = deque(maxlen=256)
inference = deque(maxlen=128)
lock = threading.Lock()


def record(target, value):
    if monitoring:
        with lock:
            target.append(value)


def describe(values):
    with lock:
        series = sorted(values)
    return (
        {
            "count": len(series),
            "p50_ms": round(series[len(series) // 2], 2),
            "p95_ms": round(series[int((len(series) - 1) * 0.95)], 2),
        }
        if series
        else {"count": 0}
    )


class Timing:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"].endswith(("/events", "/system")):
            await self.app(scope, receive, send)
            return
        started = time.perf_counter()

        async def measured(message):
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                record(latencies, (time.perf_counter() - started) * 1000)
            await send(message)

        await self.app(scope, receive, measured)


def gpu_status(*, usage=False):
    """Probe an optional NVIDIA runtime without adding a GPU dependency."""
    import subprocess

    query = "index,utilization.gpu,memory.used,memory.total" if usage else "index"
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=1,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def training_device(algorithm):
    if (
        os.getenv("LAB_DEVICE", "cpu") in {"auto", "gpu"}
        and algorithm.startswith(("XGBoost", "LightGBM"))
        and gpu_status()
    ):
        return "gpu"
    return "cpu"


def free_memory():
    from pathlib import Path

    import psutil

    available = psutil.virtual_memory().available
    group = Path("/sys/fs/cgroup")
    try:
        maximum = (group / "memory.max").read_text().strip()
        if maximum != "max":
            available = min(available, max(0, int(maximum) - int((group / "memory.current").read_text())))
    except (OSError, ValueError):
        pass
    return available


def snapshot(store):
    import psutil

    def resource_sample():
        seen = set()
        storage = 0
        for directory, _, filenames in os.walk(store.ROOT):
            for name in filenames:
                try:
                    stat = os.stat(os.path.join(directory, name), follow_symlinks=False)
                except FileNotFoundError:
                    continue
                key = (stat.st_dev, stat.st_ino)
                if key not in seen:
                    seen.add(key)
                    storage += stat.st_size
        memory = psutil.virtual_memory()
        return dict(
            cpu_percent=psutil.cpu_percent(interval=0.08),
            ram_used_mib=round(memory.used / 1024**2, 1),
            available_mib=round(free_memory() / 1024**2, 1),
            storage_mib=round(storage / 1024**2, 1),
            gpus=gpu_status(usage=True),
            queues=store.counts("job"),
            training=store.recent_training_durations(),
        )

    # Held for ten seconds across clients. A reverse proxy can serve its own workers independently.
    sample = cache.get(("monitor", int(time.monotonic() // 10)), lambda: json.dumps(resource_sample()).encode())
    return {
        **json.loads(sample),
        "threads_per_job": threads(),
        "workers": workers(),
        "cache": cache.stats(),
        "api": describe(latencies),
        "inference": describe(inference),
    }


class UploadLimit:
    def __init__(self, app, maximum):
        self.app = app
        self.maximum = maximum + 1024**2  # Allow multipart headers and the boundary.

    async def __call__(self, scope, receive, send):
        from fastapi import HTTPException
        from fastapi.responses import JSONResponse

        path = scope.get("path", "")
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or not path.endswith(("/datasets", "/sheets", "/batch"))
        ):
            await self.app(scope, receive, send)
            return
        length = dict(scope["headers"]).get(b"content-length", b"")
        if length.isdigit() and int(length) > self.maximum:
            await JSONResponse({"detail": "Upload exceeds the configured request limit"}, status_code=413)(
                scope, receive, send
            )
            return
        received = 0

        async def bounded():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > self.maximum:
                raise HTTPException(413, "Upload exceeds the configured request limit")
            return message

        await self.app(scope, bounded, send)


def disk_cached_json(directory, identity, compute):
    """Reuse an immutable explanation across isolated worker processes."""
    import hashlib
    from uuid import uuid4

    capacity = max(0, int(os.getenv("LAB_SHAP_CACHE_MB", "24"))) * 1024**2
    if not capacity:
        return compute()
    key = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    directory.mkdir(exist_ok=True)
    file = directory / (key + ".json")
    try:
        return json.loads(file.read_bytes())
    except FileNotFoundError:
        pass
    value = compute()
    encoded = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    if len(encoded) > capacity:
        return value
    temporary = directory / (uuid4().hex + ".tmp")
    try:
        temporary.write_bytes(encoded)
        temporary.replace(file)
    finally:
        temporary.unlink(missing_ok=True)
    entries = []
    for path in directory.glob("*.json"):
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        entries.append((stat.st_mtime_ns, path, stat.st_size))
    excess = sum(size for _, _, size in entries) - capacity
    for _, path, size in sorted(entries):
        if excess <= 0:
            break
        path.unlink(missing_ok=True)
        excess -= size
    return value
