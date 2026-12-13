"""Console-stream guard for the in-process llama.cpp runtime.

``llama_cpp._utils.suppress_stdout_stderr`` (llama-cpp-python 0.3.x–0.4.10)
redirects process file descriptors 1/2 to the null device, replaces the
``sys.stdout``/``sys.stderr`` globals, and restores both on exit. It saves the
saved descriptors with ``os.dup`` only at ``__enter__`` time and uses no lock,
so it is neither reentrant nor thread-safe. When two suppression windows
overlap — easy to hit here because model load, CUDA/device init, and every
grammar-compiled chat each open their own window, while GC finalizers and
Concurrent ComfyUI prompts can start another model load at any moment — the
second window saves a duplicate of the null device and, if it exits last,
restores fd 1/2 (and sometimes ``sys.stdout``/``sys.stderr``) to NUL
*permanently*. Under ComfyUI that silences every console tqdm progress bar in
every later workflow until a process restart, because tqdm binds the current
``sys.stderr`` when each bar is created while ComfyUI's own logging keeps its
startup-cached stream and may stay visible.

The guard snapshots the console descriptors and stream objects at entry and,
after the protected call returns, unconditionally re-points fd 1/2 and
``sys.stdout``/``sys.stderr`` at whatever it found. It never redirects
anything itself, so it cannot worsen the state — worst case it briefly makes
a concurrently open suppression window leak noise instead of output.

On top of that repair, :func:`install_thread_safe_suppress` (called by every
guard entry, by the console watchdog tick, and from the runtime entry points
right after ``llama_cpp`` is imported) replaces the upstream class in all
imported ``llama_cpp`` modules with an inert stand-in: a window no longer
redirects fd 1/2 or swaps ``sys.stdout``/``sys.stderr`` at all, so leaks from
overlapping windows become impossible AND sampler bars can never bind to the
null device at creation time. Native ggml/llama logging is unaffected because
modern llama-cpp-python already routes it through ``llama_log_set()`` into
Python logging.

Regression coverage: tests/test_stdstream_guard.py reproduces the exact
overlapping-window leak from llama-cpp-python, proves the neutralized class-
replacement leaves the console attached through concurrent windows, and
proves the guard repairs any remaining foreign leak.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import sys
import threading

logger = logging.getLogger(__name__)

STDOUT_FILENO = 1
STDERR_FILENO = 2

_suppress_patch_done = False
_suppress_patch_lock = threading.Lock()


def _make_thread_safe_suppress(impl_cls):
    """Neutralize upstream's stdio hijack with an inert stand-in.

    The upstream class is unsafe (overlapping windows leave fd 1/2 pinned to
    the null device forever), and even a correctly serialized window still
    kills any sampler bar created while it is open: tqdm binds the *current*
    ``sys.stderr`` object when a bar is created, and upstream points that at
    the null device for the whole window — which spans model loads lasting
    seconds to minutes. Since llama.cpp/ggml already route native logs into
    Python logging via ``llama_log_set()`` in modern llama-cpp-python, the fd
    and global hijack is redundant here, so windows are made inert and the
    console stays attached.
    """
    del impl_cls
    opened = {"count": 0}

    class InertSuppress:
        __name__ = "suppress_stdout_stderr"
        __qualname__ = "suppress_stdout_stderr"
        __module__ = "llama_cpp._utils"
        _t8_thread_safe = True

        def __init__(self, disable: bool = True):
            self._disable = bool(disable)

        def __enter__(self):
            if not self._disable:
                opened["count"] += 1
                if opened["count"] <= 3:
                    logger.info(
                        "MiniMax H3 T8: neutralized llama.cpp stdio suppression #%d "
                        "(thread %s) to keep console progress attached.",
                        opened["count"],
                        threading.current_thread().name,
                    )
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    return InertSuppress


def install_thread_safe_suppress():
    """Replace the broken suppressor in every imported llama_cpp module.

    Idempotent; a no-op until ``llama_cpp._utils`` is importable, so it is
    safe to call before the library has been imported (the guarded runtime
    calls it on every protected entry point). Modules inside llama_cpp bind
    the name via ``from ._utils import ...``, so each already-imported module
    attribute is replaced as well.
    """
    global _suppress_patch_done
    if _suppress_patch_done:
        return
    utils = sys.modules.get("llama_cpp._utils")
    if utils is None:
        return
    with _suppress_patch_lock:
        if _suppress_patch_done:
            return
        original = getattr(utils, "suppress_stdout_stderr", None)
        if original is not None and not getattr(original, "_t8_thread_safe", False):
            replacement = _make_thread_safe_suppress(original)
            utils.suppress_stdout_stderr = replacement
            for name, module in list(sys.modules.items()):
                if name.startswith("llama_cpp") and getattr(
                    module, "suppress_stdout_stderr", None
                ) is original:
                    try:
                        module.suppress_stdout_stderr = replacement
                    except Exception:
                        pass
            logger.info(
                "MiniMax H3 T8: installed thread-safe llama.cpp stdio suppressor."
            )
        _suppress_patch_done = True


_console_watchdog_state = None


def _isatty(obj):
    try:
        return bool(obj.isatty())
    except Exception:
        return False


def _fd_drifted(fd, base_fd):
    try:
        current = os.fstat(fd)
    except OSError as error:
        return True, f"fd {fd} fstat failed: {error}"
    if base_fd is None:
        return False, ""
    try:
        saved = os.fstat(base_fd)
    except OSError:
        return False, ""
    current_key = (current.st_mode, current.st_size, current.st_dev, current.st_ino)
    saved_key = (saved.st_mode, saved.st_size, saved.st_dev, saved.st_ino)
    if current_key != saved_key:
        return True, (
            f"fd {fd} moved from mode=0x{saved.st_mode:x} to mode=0x{current.st_mode:x}"
        )
    return False, ""


def console_watchdog_tick(state):
    """One watchdog pass: repair any leaked stream, return repair descriptions."""
    repairs = []
    for name, number in (("stdout", STDOUT_FILENO), ("stderr", STDERR_FILENO)):
        base_obj = state[name]
        base_fd = state[name + "_fd"]
        current_obj = getattr(sys, name)
        details = []
        if current_obj is not base_obj:
            details.append(f"sys.{name} replaced by {current_obj!r}")
        drifted, detail = _fd_drifted(number, base_fd)
        if drifted:
            details.append(detail)
        if state[name + "_tty"] and not _isatty(current_obj):
            details.append(f"sys.{name} lost its console (isatty false)")
        if not details:
            continue
        if base_fd is not None:
            try:
                os.dup2(base_fd, number)
            except OSError as error:
                details.append(f"fd {number} restore failed: {error}")
        try:
            setattr(sys, name, base_obj)
        except Exception:
            pass
        try:
            base_obj.flush()
        except Exception:
            pass
        repairs.append(name + ": " + "; ".join(details))
    if repairs:
        logger.warning("MiniMax H3 T8 console guard repaired: %s", " | ".join(repairs))
    return repairs


def _console_watchdog_loop(state):
    stop = state["stop"]
    while not stop.wait(state["interval"]):
        try:
            # Any pack may import llama_cpp at any moment; the first tick
            # after that import neutralizes its suppression windows.
            install_thread_safe_suppress()
            console_watchdog_tick(state)
        except Exception:
            pass


def start_console_watchdog(interval: float = 0.5):
    """Self-heal console streams that any library pins to the null device.

    The state of fd 1/2 and ``sys.stdout``/``sys.stderr`` when the node is
    imported is the correct state for the host application. A daemon thread
    re-checks it periodically and re-points the console whenever something
    leaked (including delayed leaks, GC finalizers, or other extensions),
    logging each repair. Short legitimate redirects may be preempted between
    checks; that trade-off is intentional in a ComfyUI host process.
    """
    global _console_watchdog_state
    if _console_watchdog_state is not None:
        return _console_watchdog_state
    try:
        stdout_fd = os.dup(STDOUT_FILENO)
    except OSError:
        stdout_fd = None
    try:
        stderr_fd = os.dup(STDERR_FILENO)
    except OSError:
        stderr_fd = None
    state = {
        "stdout": sys.stdout,
        "stderr": sys.stderr,
        "stdout_fd": stdout_fd,
        "stderr_fd": stderr_fd,
        "stdout_tty": _isatty(sys.stdout),
        "stderr_tty": _isatty(sys.stderr),
        "interval": float(interval),
        "stop": threading.Event(),
    }
    _console_watchdog_state = state
    state["thread"] = threading.Thread(
        target=_console_watchdog_loop,
        args=(state,),
        name="t8-console-guard",
        daemon=True,
    )
    state["thread"].start()
    return state


@contextlib.contextmanager
def std_stream_guard():
    """Restore console fds and stream objects after the protected block."""
    install_thread_safe_suppress()
    try:
        saved_out_fd = os.dup(STDOUT_FILENO)
    except OSError:
        saved_out_fd = None
    try:
        saved_err_fd = os.dup(STDERR_FILENO)
    except OSError:
        saved_err_fd = None
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    try:
        yield
    finally:
        if saved_err_fd is not None:
            try:
                os.dup2(saved_err_fd, STDERR_FILENO)
            except OSError:
                pass
        if saved_out_fd is not None:
            try:
                os.dup2(saved_out_fd, STDOUT_FILENO)
            except OSError:
                pass
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        for stream in (old_stdout, old_stderr):
            try:
                stream.flush()
            except (AttributeError, OSError, ValueError):
                pass
        for fd in (saved_out_fd, saved_err_fd):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        # A llama_cpp import inside the protected block was too late for the
        # entry-point install; patch now so every later window is serialized.
        install_thread_safe_suppress()


def guarded_stdstreams(func):
    """Run *func* under :func:`std_stream_guard`."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with std_stream_guard():
            return func(*args, **kwargs)

    return wrapper
