"""Regression tests for local_stdstream_guard.

llama-cpp-python's ``suppress_stdout_stderr`` (llama_cpp/_utils.py, identical
in abetlen upstream and the JamePeng fork from 0.3.x through 0.4.10) is not
reentrant: a second suppression window opened while another window is active
saves ``os.dup`` of the null device, and when it exits last it restores
fd 1/2 and ``sys.stdout``/``sys.stderr`` to NUL permanently. Under ComfyUI
that silences every console tqdm progress bar in every later workflow until a
restart. These tests reproduce the leak with a step-by-step replica of the
class and prove the guard repairs it.
"""

import os
import sys
import threading
import time
import types
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import local_stdstream_guard as lsg
from local_stdstream_guard import guarded_stdstreams, std_stream_guard


class ReplicatedSuppress:
    """Step-by-step replica of llama_cpp._utils.suppress_stdout_stderr."""

    _null_sinks = None  # mirrors the module-level outnull_file/errnull_file

    def __init__(self, disable: bool = False):
        self.disable = disable

    def __enter__(self):
        if self.disable:
            return self
        if ReplicatedSuppress._null_sinks is None:
            ReplicatedSuppress._null_sinks = (
                open(os.devnull, "w"),
                open(os.devnull, "w"),
            )
        out_null, err_null = ReplicatedSuppress._null_sinks
        self.old_stdout_fileno_undup = 1
        self.old_stderr_fileno_undup = 2
        self.old_stdout_fileno = os.dup(self.old_stdout_fileno_undup)
        self.old_stderr_fileno = os.dup(self.old_stderr_fileno_undup)
        self.old_stdout = sys.stdout
        self.old_stderr = sys.stderr
        os.dup2(out_null.fileno(), self.old_stdout_fileno_undup)
        os.dup2(err_null.fileno(), self.old_stderr_fileno_undup)
        sys.stdout = out_null
        sys.stderr = err_null
        return self

    def __exit__(self, *_):
        if self.disable:
            return
        sys.stdout = self.old_stdout
        sys.stderr = self.old_stderr
        os.dup2(self.old_stdout_fileno, self.old_stdout_fileno_undup)
        os.dup2(self.old_stderr_fileno, self.old_stderr_fileno_undup)
        os.close(self.old_stdout_fileno)
        os.close(self.old_stderr_fileno)


def swapped_suppression_windows():
    """A.enter; B.enter (A still open); A.exit; B.exit — the interleaved race."""
    a = ReplicatedSuppress()
    b = ReplicatedSuppress()
    a.__enter__()
    b.__enter__()
    a.__exit__(None, None, None)
    b.__exit__(None, None, None)


def nested_suppression_windows():
    """Correctly nested windows: A.enter; B.enter; B.exit; A.exit — clean."""
    a = ReplicatedSuppress()
    b = ReplicatedSuppress()
    a.__enter__()
    b.__enter__()
    b.__exit__(None, None, None)
    a.__exit__(None, None, None)


def null_device_mode():
    fd = os.open(os.devnull, os.O_WRONLY)
    try:
        return os.fstat(fd).st_mode
    finally:
        os.close(fd)


class StdStreamGuardTests(unittest.TestCase):
    def test_replica_leaks_streams_without_guard(self):
        """Documents the bug this guard exists to repair."""
        base_stdout, base_stderr = sys.stdout, sys.stderr
        keep_out, keep_err = os.dup(1), os.dup(2)
        keep_mode = os.fstat(keep_err).st_mode
        try:
            swapped_suppression_windows()
            self.assertIsNot(sys.stdout, base_stdout)
            self.assertIsNot(sys.stderr, base_stderr)
            if keep_mode != null_device_mode():
                self.assertEqual(os.fstat(2).st_mode, null_device_mode())
                self.assertEqual(os.fstat(1).st_mode, null_device_mode())
        finally:
            os.dup2(keep_out, 1)
            os.dup2(keep_err, 2)
            sys.stdout, sys.stderr = base_stdout, base_stderr
            os.close(keep_out)
            os.close(keep_err)
            sys.stdout.flush()
            sys.stderr.flush()

    def test_guard_repairs_swapped_suppression(self):
        base_out, base_err = os.fstat(1), os.fstat(2)
        base_stdout, base_stderr = sys.stdout, sys.stderr

        @guarded_stdstreams
        def llama_work():
            swapped_suppression_windows()

        llama_work()
        self.assertEqual(os.fstat(1).st_mode, base_out.st_mode)
        self.assertEqual(os.fstat(2).st_mode, base_err.st_mode)
        self.assertIs(sys.stdout, base_stdout)
        self.assertIs(sys.stderr, base_stderr)

    def test_guard_passes_through_clean_nested_windows(self):
        base_out, base_err = os.fstat(1), os.fstat(2)
        base_stdout, base_stderr = sys.stdout, sys.stderr

        @guarded_stdstreams
        def llama_work():
            nested_suppression_windows()

        llama_work()
        self.assertEqual(os.fstat(1).st_mode, base_out.st_mode)
        self.assertEqual(os.fstat(2).st_mode, base_err.st_mode)
        self.assertIs(sys.stdout, base_stdout)
        self.assertIs(sys.stderr, base_stderr)

    def test_guard_repairs_object_only_hijack(self):
        sentinel_stdout, sentinel_stderr = object(), object()
        base_stdout, base_stderr = sys.stdout, sys.stderr
        with std_stream_guard():
            sys.stdout = sentinel_stdout
            sys.stderr = sentinel_stderr
        self.assertIs(sys.stdout, base_stdout)
        self.assertIs(sys.stderr, base_stderr)

    def test_nested_guards_restore_outer_state(self):
        base_stdout, base_stderr = sys.stdout, sys.stderr
        with std_stream_guard():
            with std_stream_guard():
                sys.stderr = object()
            self.assertIs(sys.stderr, base_stderr)
        self.assertIs(sys.stdout, base_stdout)
        self.assertIs(sys.stderr, base_stderr)

    def test_guard_restores_even_when_body_raises(self):
        base_stdout, base_stderr = sys.stdout, sys.stderr

        @guarded_stdstreams
        def failing_llama_work():
            sys.stdout = object()
            sys.stderr = object()
            raise RuntimeError("inference failed")

        with self.assertRaises(RuntimeError):
            failing_llama_work()
        self.assertIs(sys.stdout, base_stdout)
        self.assertIs(sys.stderr, base_stderr)

    def test_decorator_preserves_metadata(self):
        @guarded_stdstreams
        def documented_function():
            """Original docstring."""

        self.assertEqual(documented_function.__name__, "documented_function")
        self.assertEqual(documented_function.__doc__, "Original docstring.")


class InertSuppressorTests(unittest.TestCase):
    def test_windows_are_inert_and_nesting_stays_attached(self):
        base_out, base_err = os.fstat(1), os.fstat(2)
        base_stdout, base_stderr = sys.stdout, sys.stderr
        safe = lsg._make_thread_safe_suppress(ReplicatedSuppress)
        with safe(disable=False):
            with safe(disable=False):
                self.assertIs(sys.stderr, base_stderr)  # never hijacked
                self.assertEqual(os.fstat(2).st_mode, base_err.st_mode)
        self.assertIs(sys.stdout, base_stdout)
        self.assertIs(sys.stderr, base_stderr)
        self.assertEqual(os.fstat(1).st_mode, base_out.st_mode)
        self.assertEqual(os.fstat(2).st_mode, base_err.st_mode)

    def test_concurrent_windows_leave_console_attached(self):
        base_stdout, base_stderr = sys.stdout, sys.stderr
        safe = lsg._make_thread_safe_suppress(ReplicatedSuppress)
        both_in = threading.Barrier(2, timeout=5)
        observed = []
        results = []

        def worker():
            with safe(disable=False):
                both_in.wait()  # both windows are open at the same time
                observed.append((sys.stdout is base_stdout, sys.stderr is base_stderr))

        threads = [threading.Thread(target=worker) for _ in range(2)]
        for t in threads:
            t.start()
        try:
            for t in threads:
                t.join(10)
        except Exception as error:  # pragma: no cover
            results.append(str(error))
        self.assertEqual(len(observed), 2)
        self.assertTrue(all(observed))
        self.assertIs(sys.stdout, base_stdout)
        self.assertIs(sys.stderr, base_stderr)

    def test_inert_window_releases_after_exception(self):
        base_stderr = sys.stderr
        safe = lsg._make_thread_safe_suppress(ReplicatedSuppress)
        with self.assertRaises(RuntimeError):
            with safe(disable=False):
                raise RuntimeError("boom")
        self.assertIs(sys.stderr, base_stderr)


class ThreadSafeSuppressInstallTests(unittest.TestCase):
    def setUp(self):
        self._saved_done = lsg._suppress_patch_done
        self._saved_utils = sys.modules.pop("llama_cpp._utils", None)
        lsg._suppress_patch_done = False

    def tearDown(self):
        lsg._suppress_patch_done = self._saved_done
        sys.modules.pop("llama_cpp._utils", None)
        sys.modules.pop("llama_cpp_test_sub.llama", None)
        if self._saved_utils is not None:
            sys.modules["llama_cpp._utils"] = self._saved_utils

    def test_install_replaces_every_bound_module_attribute(self):
        original = ReplicatedSuppress
        utils = types.ModuleType("llama_cpp._utils")
        utils.suppress_stdout_stderr = original
        llama = types.ModuleType("llama_cpp_test_sub.llama")
        llama.suppress_stdout_stderr = original
        sys.modules["llama_cpp._utils"] = utils
        sys.modules["llama_cpp_test_sub.llama"] = llama
        lsg.install_thread_safe_suppress()
        self.assertTrue(getattr(utils.suppress_stdout_stderr, "_t8_thread_safe", False))
        self.assertIs(llama.suppress_stdout_stderr, utils.suppress_stdout_stderr)
        replacement = utils.suppress_stdout_stderr
        lsg._suppress_patch_done = False
        lsg.install_thread_safe_suppress()
        self.assertIs(utils.suppress_stdout_stderr, replacement)  # marker skips rewrap

    def test_install_defers_until_library_imported(self):
        lsg.install_thread_safe_suppress()
        self.assertFalse(lsg._suppress_patch_done)  # retried on the next guard entry


class ConsoleWatchdogTests(unittest.TestCase):
    def setUp(self):
        import logging

        logging.disable(logging.CRITICAL)
        self._dups = []

    def tearDown(self):
        import logging

        logging.disable(logging.NOTSET)
        for fd in self._dups:
            try:
                os.close(fd)
            except OSError:
                pass

    def _make_state(self):
        state = {
            "stdout": sys.stdout,
            "stderr": sys.stderr,
            "stdout_fd": os.dup(1),
            "stderr_fd": os.dup(2),
            "stdout_tty": lsg._isatty(sys.stdout),
            "stderr_tty": lsg._isatty(sys.stderr),
            "interval": 999.0,
            "stop": threading.Event(),
        }
        self._dups.extend([state["stdout_fd"], state["stderr_fd"]])
        return state

    def test_tick_is_noop_on_healthy_streams(self):
        self.assertEqual(lsg.console_watchdog_tick(self._make_state()), [])

    def test_tick_repairs_fd_and_object_leak(self):
        base_stderr = sys.stderr
        base_mode = os.fstat(2).st_mode
        state = self._make_state()
        with open(os.devnull, "w") as null:
            sys.stderr = null
            os.dup2(null.fileno(), 2)
            try:
                repairs = lsg.console_watchdog_tick(state)
            finally:
                pass
        self.assertTrue(any(r.startswith("stderr") for r in repairs))
        self.assertIs(sys.stderr, base_stderr)
        self.assertEqual(os.fstat(2).st_mode, base_mode)
        self.assertEqual(lsg.console_watchdog_tick(state), [])  # healthy again

    def test_tick_repairs_object_only_hijack(self):
        base_stdout = sys.stdout
        state = self._make_state()
        sys.stdout = object()
        try:
            repairs = lsg.console_watchdog_tick(state)
        finally:
            pass
        self.assertTrue(any(r.startswith("stdout") for r in repairs))
        self.assertIs(sys.stdout, base_stdout)


if __name__ == "__main__":
    unittest.main()
