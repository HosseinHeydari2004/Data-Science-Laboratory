"""Persistent worker with cooperative cancellation and restart recovery."""

import logging
import multiprocessing
import os
import signal
import time

from . import performance, services, store
from .eda.engine import worker_analysis
from .eda.model_charts import model_chart_job

logger = logging.getLogger(__name__)


class Cancelled(Exception):
    pass


def execute(job):
    identifier = job["id"]
    experiment = job["payload"].get("experiment") if job["kind"] == "training" else None
    logs = list(job["logs"])
    last_update = 0.0
    last_progress = None

    def progress(message, done, total):
        nonlocal last_progress, last_update
        logs.append(message)
        now = time.monotonic()
        if (done, total) == last_progress and now - last_update < 0.2:
            return
        last_progress = (done, total)
        last_update = now
        if (
            store.change("job", identifier, {"logs": logs[-150:], "progress": [done, total]}, expected="running")
            is None
        ):
            raise Cancelled

    try:
        if experiment:
            store.change("experiment", experiment, {}, status="running", expected="queued")
        operations = {
            "training": services.train_job,
            "optimize": services.optimize,
            "explain": services.explain,
            "eda": worker_analysis,
            "eda_model": model_chart_job,
        }
        result = operations[job["kind"]](job["payload"], progress)
        if experiment:
            store.persist_evaluation(experiment, result)
        finished = store.now()
        with store.engine.begin() as conn:
            saved = store.change(
                "job",
                identifier,
                {
                    "result": {"experiment": experiment} if experiment else result,
                    "finished": finished,
                    "progress": [1, 1],
                    "logs": [*logs[-149:], "Completed"],
                },
                status="completed",
                expected="running",
                connection=conn,
            )
            if saved is not None and experiment:
                store.change("experiment", experiment, result, status="completed", expected="running", connection=conn)
        if saved is None:
            raise Cancelled
    except Cancelled:
        if experiment:
            store.remove_experiment_artifacts(experiment)
            store.change("experiment", experiment, {"finished": store.now()}, status="cancelled", expected="running")
    except Exception as error:
        if experiment:
            store.remove_experiment_artifacts(experiment)
        logger.exception("Job %s failed", identifier)
        message = (
            str(error)[:1500]
            if isinstance(error, (ValueError, TypeError, LookupError))
            else f"{type(error).__name__}. Check worker logs."
        )
        failed = {"error": message, "finished": store.now(), "logs": [*logs[-149:], message]}
        with store.engine.begin() as conn:
            store.change("job", identifier, failed, status="failed", expected="running", connection=conn)
            if experiment:
                store.change("experiment", experiment, failed, status="failed", expected="running", connection=conn)


def recover():
    for job in store.list_records("job"):
        if job["status"] == "running":
            with store.engine.begin() as conn:
                store.change(
                    "job",
                    job["id"],
                    {"error": "Worker was interrupted", "finished": store.now()},
                    status="failed",
                    expected="running",
                    connection=conn,
                )
                if job["kind"] == "training":
                    store.change(
                        "experiment",
                        job["payload"]["experiment"],
                        {"error": "Worker was interrupted", "finished": store.now()},
                        status="failed",
                        expected="running",
                        connection=conn,
                    )

            if job["kind"] == "training":
                store.remove_experiment_artifacts(job["payload"]["experiment"])


def stop_process(process):
    if process.is_alive():
        process.terminate()
        process.join(timeout=2)
    if process.is_alive():
        process.kill()
    process.join()
    process.close()


def reap(job, error):
    with store.engine.begin() as conn:
        changed = store.change(
            "job",
            job["id"],
            {"finished": store.now(), "error": error},
            status="failed",
            expected="running",
            connection=conn,
        )
        if job["kind"] == "training" and (changed or error == "Job cancelled"):
            identifier = job["payload"]["experiment"]
            if changed:
                store.change(
                    "experiment",
                    identifier,
                    {"finished": store.now(), "error": error},
                    status="failed",
                    expected="running",
                    connection=conn,
                )
    if job["kind"] == "training" and (changed or error == "Job cancelled"):
        store.remove_experiment_artifacts(job["payload"]["experiment"])


def main():
    logging.basicConfig(level=logging.INFO)

    def shutdown(_signum, _frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, shutdown)
    recover()
    performance.constrain_threads()
    capacity = services.worker_limit()
    if os.getenv("LAB_DEVICE", "cpu") in {"auto", "gpu"} and performance.gpu_status():
        capacity = 1
    timeout = max(1, int(os.getenv("LAB_JOB_TIMEOUT_SECONDS", "1800")))
    minimum_memory = max(0, int(os.getenv("LAB_MIN_FREE_MB", "256"))) * 1024**2
    context = multiprocessing.get_context("spawn")
    running = {}
    try:
        while True:
            for identifier, (process, job, start) in list(running.items()):
                state = store.get("job", identifier, details=False)["status"]
                error = None
                if state == "cancelled":
                    error = "Job cancelled"
                elif state == "running" and time.monotonic() - start > timeout:
                    error = f"Job exceeded the {timeout}s execution limit"
                elif not process.is_alive() and state == "running":
                    error = f"Worker exited before completing the job (exit {process.exitcode})"
                if error or not process.is_alive():
                    stop_process(process)
                    if error:
                        reap(job, error)
                    del running[identifier]
            if len(running) < capacity and performance.free_memory() >= minimum_memory:
                if job := store.claim():
                    process = context.Process(target=execute, args=(job,), daemon=True)
                    try:
                        process.start()
                    except OSError:
                        logger.exception("Could not start worker")
                        reap(job, "Could not start worker process")
                    else:
                        running[job["id"]] = (process, job, time.monotonic())
                    continue
            time.sleep(0.35)
    finally:
        for process, job, _ in running.values():
            stop_process(process)
            reap(job, "Worker stopped during execution")


if __name__ == "__main__":
    main()
