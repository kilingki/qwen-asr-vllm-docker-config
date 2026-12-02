import asyncio
import os
import signal
from typing import Any, Protocol

import httpx

from .config import (
    ASR_BASE_URL,
    ASR_GENERATION_CONFIG,
    ASR_GPU_MEMORY_UTILIZATION,
    ASR_MAX_MODEL_LEN,
    ASR_MODEL,
    ASR_MODEL_PATH,
    LOAD_TIMEOUT_SECONDS,
    QWEN_ASR_INTERNAL_HOST,
    QWEN_ASR_INTERNAL_PORT,
    WORKER_STOP_TIMEOUT_SECONDS,
)


class ControlError(Exception):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


class WorkerFailure(Exception):
    def __init__(self, message: str, residency: str) -> None:
        super().__init__(message)
        self.residency = residency
        self.message = message


class ModelWorker(Protocol):
    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    def is_alive(self) -> bool | None:
        """False only if no process is left, None if that cannot be checked."""
        ...


def _group_alive(pid: int) -> bool | None:
    """Whether a process of this group or session can still own GPU memory.

    Zombies own nothing, and killpg(pid, 0) cannot tell them apart.
    """
    unknown = False
    try:
        names = os.listdir("/proc")
    except OSError:
        return None
    for name in names:
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", encoding="utf-8", errors="replace") as stat:
                fields = stat.read().rsplit(")", 1)[1].split()
            state, group, session = fields[0], int(fields[2]), int(fields[3])
        except (FileNotFoundError, ProcessLookupError):
            continue
        except (OSError, IndexError, ValueError):
            unknown = True
            continue
        if pid in (group, session) and state not in ("Z", "X", "x"):
            return True
    return None if unknown else False


class QwenServeWorker:
    def __init__(self) -> None:
        self._proc: asyncio.subprocess.Process | None = None
        self._pid: int | None = None

    def is_alive(self) -> bool | None:
        if self._pid is None:
            return False
        return _group_alive(self._pid)

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    async def start(self) -> None:
        try:
            if self.is_alive() is not False:
                raise WorkerFailure("a previous worker may still be running", "unknown")
            self._proc = await asyncio.create_subprocess_exec(
                "qwen-asr-serve",
                ASR_MODEL_PATH,
                "--host",
                QWEN_ASR_INTERNAL_HOST,
                "--port",
                str(QWEN_ASR_INTERNAL_PORT),
                "--served-model-name",
                ASR_MODEL,
                "--gpu-memory-utilization",
                ASR_GPU_MEMORY_UTILIZATION,
                "--max-model-len",
                str(ASR_MAX_MODEL_LEN),
                "--generation-config",
                ASR_GENERATION_CONFIG,
                start_new_session=True,
            )
            self._pid = self._proc.pid
            await self._wait_until_models()
        except Exception as exc:
            raise WorkerFailure(str(exc), await self._discard()) from exc

    async def _discard(self) -> str:
        """Stop what a failed start left behind and report what is left."""
        try:
            await self.stop()
        except WorkerFailure as exc:
            return exc.residency
        return "not_resident"

    async def stop(self) -> None:
        proc = self._proc
        pid = self._pid
        if proc is None and pid is None:
            return
        if self.is_alive() is False:
            self._proc = None
            self._pid = None
            return
        self._signal_group(pid, proc, signal.SIGTERM)
        if await self._wait_dead(WORKER_STOP_TIMEOUT_SECONDS):
            self._proc = None
            self._pid = None
            return
        self._signal_group(pid, proc, signal.SIGKILL)
        if await self._wait_dead(WORKER_STOP_TIMEOUT_SECONDS):
            self._proc = None
            self._pid = None
            return
        residency = "resident" if self.is_alive() is True else "unknown"
        raise WorkerFailure("failed to release model", residency)

    def _signal_group(
        self,
        pid: int | None,
        proc: asyncio.subprocess.Process | None,
        sig: int,
    ) -> None:
        if pid is not None:
            try:
                os.killpg(pid, sig)
            except ProcessLookupError:
                return
            except OSError as exc:
                raise WorkerFailure(
                    f"failed to signal worker: {exc}",
                    "unknown",
                ) from exc
            return
        if proc is None:
            return
        if sig == signal.SIGKILL:
            proc.kill()
        else:
            proc.send_signal(sig)

    async def _wait_dead(self, timeout: float) -> bool:
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            proc = self._proc
            if proc is not None and proc.returncode is None:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    return self.is_alive() is False
                try:
                    await asyncio.wait_for(proc.wait(), timeout=min(0.2, remaining))
                except (TimeoutError, asyncio.TimeoutError):
                    pass
            if self.is_alive() is False:
                return True
            if asyncio.get_running_loop().time() >= deadline:
                return False
            await asyncio.sleep(0.2)

    async def _wait_until_models(self) -> None:
        deadline = asyncio.get_running_loop().time() + LOAD_TIMEOUT_SECONDS
        url = f"{ASR_BASE_URL}/models"
        async with httpx.AsyncClient(timeout=5.0) as client:
            while True:
                if self._proc is not None and self._proc.returncode is not None:
                    raise WorkerFailure(
                        f"qwen-asr-serve exited with status {self._proc.returncode}",
                        "unknown",
                    )
                try:
                    response = await client.get(url)
                    if response.status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                if asyncio.get_running_loop().time() >= deadline:
                    raise WorkerFailure("model did not become ready", "unknown")
                await asyncio.sleep(0.5)


class Lifecycle:
    def __init__(self, worker: ModelWorker | None = None) -> None:
        self._worker = worker if worker is not None else QwenServeWorker()
        self._lock = asyncio.Lock()
        self._state = "unloaded"
        self._residency = "not_resident"
        self._active = 0
        self._last_error: dict[str, str] | None = None
        self._operation: asyncio.Task[dict[str, Any]] | None = None
        self._status_fault: str | None = None
        self._lost = False

    def install_worker(self, worker: ModelWorker) -> None:
        self._worker = worker

    def worker_alive(self) -> bool:
        return self._worker.is_alive() is True

    def _running(self) -> bool:
        # A dead leader can leave its group alive, which is_alive() still reports.
        return getattr(self._worker, "is_running", self._worker.is_alive)()

    def _notice_lost_worker(self) -> None:
        """A worker can die while nothing is being asked of it. Never restarts it."""
        if self._state == "ready" and not self._running():
            self._lost = True
            self._state = "failed"
            self._last_error = {"code": "WORKER_LOST", "message": "worker exited while ready"}
        if self._state == "failed" and self._lost:
            alive = self._worker.is_alive()
            self._residency = {True: "resident", False: "not_resident", None: "unknown"}[alive]

    def fail_status(self, message: str = "status is unavailable") -> None:
        self._status_fault = message

    async def status(self) -> dict[str, Any]:
        async with self._lock:
            if self._status_fault is not None:
                raise ControlError(500, "STATUS_FAILED", self._status_fault)
            self._notice_lost_worker()
            return self._snapshot()

    async def load(self) -> dict[str, Any]:
        async with self._lock:
            self._notice_lost_worker()
            if self._state == "ready":
                return self._snapshot()
            if self._state == "loading" and self._operation is not None:
                task = self._operation
            elif self._state == "unloading":
                raise ControlError(
                    409,
                    "LIFECYCLE_CONFLICT",
                    "unload is in progress",
                )
            elif self._state == "failed" and self._residency != "not_resident":
                raise ControlError(
                    409,
                    "LIFECYCLE_CONFLICT",
                    "load is not allowed while residency remains",
                )
            else:
                self._state = "loading"
                self._lost = False
                task = asyncio.create_task(self._run_load())
                self._operation = task
        return await self._await_operation(task)

    async def unload(self) -> dict[str, Any]:
        async with self._lock:
            self._notice_lost_worker()
            if self._state == "unloading" and self._operation is not None:
                task = self._operation
            elif self._state == "loading":
                raise ControlError(
                    409,
                    "LIFECYCLE_CONFLICT",
                    "load is in progress",
                )
            elif self._active > 0:
                raise ControlError(
                    409,
                    "BUSY",
                    "runtime has active inference requests",
                )
            elif self._state == "unloaded" and self._residency == "not_resident":
                return self._snapshot()
            elif self._state == "failed" and self._residency == "not_resident":
                self._state = "unloaded"
                self._residency = "not_resident"
                self._last_error = None
                return self._snapshot()
            else:
                self._state = "unloading"
                self._lost = False
                task = asyncio.create_task(self._run_unload())
                self._operation = task
        return await self._await_operation(task)

    async def try_admit(self) -> bool:
        async with self._lock:
            self._notice_lost_worker()
            if self._state != "ready":
                return False
            self._active += 1
            return True

    async def release(self) -> None:
        async with self._lock:
            if self._active > 0:
                self._active -= 1

    async def shutdown(self) -> None:
        if self._worker.is_alive() is not False:
            try:
                await self._worker.stop()
            except WorkerFailure:
                pass

    async def _await_operation(self, task: asyncio.Task[dict[str, Any]]) -> dict[str, Any]:
        try:
            return await asyncio.shield(task)
        except WorkerFailure as exc:
            code = getattr(exc, "control_code", "LOAD_FAILED")
            raise ControlError(500, code, exc.message) from exc

    async def _run_load(self) -> dict[str, Any]:
        task = asyncio.current_task()
        if task is not None:
            task.set_name("load")
        try:
            await self._worker.start()
        except WorkerFailure as exc:
            async with self._lock:
                self._state = "failed"
                self._residency = exc.residency
                self._last_error = {"code": "LOAD_FAILED", "message": exc.message}
                self._operation = None
            exc.control_code = "LOAD_FAILED"  # type: ignore[attr-defined]
            raise
        except Exception as exc:
            async with self._lock:
                self._state = "failed"
                self._residency = "unknown"
                self._last_error = {"code": "LOAD_FAILED", "message": str(exc)}
                self._operation = None
            failure = WorkerFailure(str(exc), "unknown")
            failure.control_code = "LOAD_FAILED"  # type: ignore[attr-defined]
            raise failure from exc
        async with self._lock:
            self._state = "ready"
            self._residency = "resident"
            self._last_error = None
            self._operation = None
            return self._snapshot()

    async def _run_unload(self) -> dict[str, Any]:
        task = asyncio.current_task()
        if task is not None:
            task.set_name("unload")
        try:
            await self._worker.stop()
        except WorkerFailure as exc:
            async with self._lock:
                self._state = "failed"
                self._residency = exc.residency
                self._last_error = {"code": "UNLOAD_FAILED", "message": exc.message}
                self._operation = None
            exc.control_code = "UNLOAD_FAILED"  # type: ignore[attr-defined]
            raise
        except Exception as exc:
            async with self._lock:
                alive: bool | None = False
                try:
                    alive = self._worker.is_alive()
                except Exception:
                    residency = "unknown"
                else:
                    residency = "resident" if alive is True else "unknown"
                self._state = "failed"
                self._residency = residency
                self._last_error = {"code": "UNLOAD_FAILED", "message": str(exc)}
                self._operation = None
            failure = WorkerFailure(str(exc), residency)
            failure.control_code = "UNLOAD_FAILED"  # type: ignore[attr-defined]
            raise failure from exc
        async with self._lock:
            self._state = "unloaded"
            self._residency = "not_resident"
            self._active = 0
            self._last_error = None
            self._operation = None
            return self._snapshot()

    def _snapshot(self) -> dict[str, Any]:
        last_error = None if self._last_error is None else dict(self._last_error)
        return {
            "state": self._state,
            "residency": self._residency,
            "active_requests": self._active,
            "last_error": last_error,
        }
