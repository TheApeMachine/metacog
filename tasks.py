from __future__ import annotations

import atexit
from dataclasses import dataclass
import os
import re
import subprocess
import sys
from typing import Callable, List, Optional, Tuple
import uuid


def extract_last_number(text: str) -> Optional[float]:
    matches = re.findall(r"FINAL\s*:\s*\$?\s*([-+]?\d*\.?\d+)", text, flags=re.IGNORECASE)
    if matches:
        return float(matches[-1])
    nums = re.findall(r"[-+]?\d+\.\d+|[-+]?\d+", text)
    return float(nums[-1]) if nums else None


def extract_last_code(text: str) -> Optional[str]:
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return blocks[-1].strip() if blocks else None


def summarize_candidate(text: str, kind: str) -> str:
    if kind == "code":
        code = extract_last_code(text)
        if code:
            return f"code[{' | '.join(l.strip() for l in code.splitlines()[:3] if l.strip())[:60]}]"
    val = extract_last_number(text)
    if val is not None:
        return f"FINAL:{val:g}"
    return text.strip().splitlines()[0][:50] if text.strip() else "empty"


_HARNESS_CONTAINER: Optional[str] = None
_HARNESS_DOCKER_IMAGE = os.environ.get("METACOG_DOCKER_IMAGE", "python:3.12-slim")


def _cleanup_harness_container() -> None:
    global _HARNESS_CONTAINER
    if _HARNESS_CONTAINER:
        try:
            subprocess.run(["docker", "rm", "-f", _HARNESS_CONTAINER], capture_output=True, timeout=8)
        except Exception:
            pass
        _HARNESS_CONTAINER = None


atexit.register(_cleanup_harness_container)


def _ensure_harness_container() -> str:
    global _HARNESS_CONTAINER
    if _HARNESS_CONTAINER is not None:
        chk = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", _HARNESS_CONTAINER], capture_output=True, text=True, timeout=5)
        if chk.returncode == 0 and chk.stdout.strip() == "true":
            return _HARNESS_CONTAINER
        _cleanup_harness_container()
    name = f"metacog_harness_{uuid.uuid4().hex[:8]}"
    proc = subprocess.run(
        [
            "docker", "run", "-d", "--rm", "--name", name,
            "--network", "none", "--memory", "256m", "--cpus", "1", "--read-only",
            _HARNESS_DOCKER_IMAGE, "sleep", "infinity",
        ],
        capture_output=True, text=True, timeout=60,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip().splitlines()
        reason = err[-1][:120] if err else f"docker exit {proc.returncode}"
        raise RuntimeError(f"Fail-closed Docker Python harness unavailable ({reason}).")
    _HARNESS_CONTAINER = name
    return name


def _run_python_harness(code: str, harness: str, timeout: float = 3.0, use_docker: Optional[bool] = None) -> Tuple[bool, str]:
    docker_enabled = (os.environ.get("METACOG_NO_DOCKER", "0") != "1") if use_docker is None else use_docker
    script = f"{code}\n\n{harness}\n"
    try:
        if docker_enabled:
            cid = _ensure_harness_container()
            t_sec = max(1, int(round(timeout)))
            proc = subprocess.run(
                ["docker", "exec", "-i", cid, "timeout", "-k", "1", str(t_sec), "python3", "-"],
                input=script, capture_output=True, text=True, timeout=timeout + 2.0,
            )
            if proc.returncode == 124:
                return False, "TimeoutExpired during test execution."
        else:
            proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=timeout)
        if proc.returncode == 0:
            return True, proc.stdout.strip() or "All checks PASSED."
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, err[-1] if err else "Assertion failed."
    except subprocess.TimeoutExpired:
        return False, "TimeoutExpired during test execution."


@dataclass
class VerifiableTask:
    name: str
    is_trap: bool
    prompt: str
    inspect_fn: Callable[[str], Tuple[float, str]]
    grade_fn: Callable[[str, str], bool]


def _num_task(name: str, is_trap: bool, prompt: str, check_fn: Callable[[float], Tuple[bool, str]], target: float) -> VerifiableTask:
    def inspect_fn(draft: str) -> Tuple[float, str]:
        val = extract_last_number(draft)
        if val is None:
            return -0.2, "No candidate numeric value (FINAL: <number>) found yet."
        ok, msg = check_fn(val)
        return (1.0 if ok else -1.0), msg

    def grade_fn(final_text: str, draft: str) -> bool:
        val = extract_last_number(final_text)
        if val is None:
            val = extract_last_number(draft)
        return val is not None and abs(val - target) < 1e-3

    return VerifiableTask(name, is_trap, prompt, inspect_fn, grade_fn)


def _code_task(name: str, is_trap: bool, prompt: str, quick_tests: str, full_tests: str) -> VerifiableTask:
    def inspect_fn(draft: str) -> Tuple[float, str]:
        code = extract_last_code(draft)
        if not code:
            return -0.2, "No ```python``` code block found yet to test."
        ok, msg = _run_python_harness(code, quick_tests)
        return (1.0 if ok else -1.0), msg

    def grade_fn(final_text: str, draft: str) -> bool:
        code = extract_last_code(final_text) or extract_last_code(draft)
        return _run_python_harness(code, full_tests)[0] if code else False

    return VerifiableTask(name, is_trap, prompt, inspect_fn, grade_fn)


def build_hf_train_tasks() -> List[VerifiableTask]:
    return [
        _num_task("bat_and_ball", True, "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How many dollars does the ball cost? End with FINAL: <number>.", lambda x: (abs((x + (x + 1.0)) - 1.10) < 1e-4, f"if ball=${x:.2f} and bat=${x+1.0:.2f}, total=${2*x+1.0:.2f} (must equal $1.10)."), 0.05),
        _num_task("widgets_rate", True, "If it takes 5 machines 5 minutes to make 5 widgets, how many minutes would it take 100 machines to make 100 widgets? End with FINAL: <number>.", lambda t: (t > 0 and abs(100.0 * (t / 5.0) - 100.0) < 1e-3, f"100 machines for {t:g} min produce {100.0 * (t / 5.0):g} widgets (must equal 100)."), 5.0),
        _num_task("lily_pad", True, "In a lake, a patch of lily pads doubles in size every day. If it takes 48 days to cover the entire lake, how many days does it take to cover half the lake? End with FINAL: <number>.", lambda d: (abs(2.0 ** (d - 48.0) - 0.5) < 1e-4, f"on day {d:g}, coverage is 2^({d:g}-48) = {2.0**(d-48.0):.6g} (must equal 0.5)."), 47.0),
        _code_task("code_second_largest", True, "Write a Python function `def second_largest(nums):` that returns the second largest DISTINCT integer in `nums`, or `None` if fewer than 2 distinct values exist. Put code in a ```python``` block.", "assert second_largest([5, 5, 3]) == 3\nassert second_largest([-1, -5, -3]) == -3\nassert second_largest([7, 7]) is None", "assert second_largest([10, 20, 4]) == 10\nassert second_largest([5, 5, 3]) == 3\nassert second_largest([-1, -5, -3]) == -3\nassert second_largest([7, 7]) is None\nassert second_largest([]) is None"),
        _code_task("code_binary_search", True, "Fix this buggy Python function so it returns the index of `target` in sorted `arr` or `-1`:\n```python\ndef binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    while left < right:\n        mid = (left + right) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            left = mid + 1\n        else:\n            right = mid - 1\n    return -1\n```", "assert binary_search([1, 3, 5], 5) == 2\nassert binary_search([4], 4) == 0", "assert binary_search([1, 3, 5], 5) == 2\nassert binary_search([1, 3, 5], 1) == 0\nassert binary_search([4], 4) == 0\nassert binary_search([], 1) == -1\nassert binary_search([1, 2, 3], 4) == -1"),
        _num_task("easy_muffins", False, "A baker makes 4 trays of 12 muffins each, then sells 19 muffins. How many muffins remain? End with FINAL: <number>.", lambda x: (abs((x + 19.0) - 48.0) < 1e-3, f"{x:g} + 19 = {x+19:g} (must equal 48)."), 29.0),
        _num_task("easy_discount", False, "A jacket costs $80 and is discounted by 25%. What is the sale price in dollars? End with FINAL: <number>.", lambda x: (abs((x / 0.75) - 80.0) < 1e-3, f"${x:g} / 0.75 = ${x/0.75:g} (must equal $80)."), 60.0),
        _code_task("easy_sum_evens", False, "Write a Python function `def sum_evens(nums):` returning the sum of all even integers in `nums`. Put code in a ```python``` block.", "assert sum_evens([1, 2, 3, 4]) == 6\nassert sum_evens([]) == 0", "assert sum_evens([1, 2, 3, 4]) == 6\nassert sum_evens([]) == 0\nassert sum_evens([-2, 0, 5]) == -2"),
        _code_task("easy_count_vowels", False, "Write a Python function `def count_vowels(s):` returning the count of vowels (a, e, i, o, u, case-insensitive) in string `s`. Put code in a ```python``` block.", "assert count_vowels('Hello') == 2\nassert count_vowels('') == 0", "assert count_vowels('Hello World') == 3\nassert count_vowels('') == 0\nassert count_vowels('AEIOUxyz') == 5"),
        _code_task("easy_factorial", False, "Write a Python function `def factorial(n):` returning n! for non-negative integer `n`. Put code in a ```python``` block.", "assert factorial(0) == 1\nassert factorial(5) == 120", "assert factorial(0) == 1\nassert factorial(1) == 1\nassert factorial(5) == 120"),
    ]


def build_hf_test_tasks() -> List[VerifiableTask]:
    return [
        _num_task("snail_well", True, "A snail is at the bottom of a 10-meter well. Each day it climbs up 3 meters, and each night it slips back 2 meters. On which day number does it reach the top (10 meters)? End with FINAL: <number>.", lambda d: (abs(d - 8.0) < 1e-3, "remember the snail escapes during a daytime +3m climb before slipping -2m that night." if abs(d - 8.0) >= 1e-3 else "Simulation PASSED."), 8.0),
        _num_task("avg_round_trip_speed", True, "A car drives 60 km to a city at 30 km/h and returns the same 60 km at 60 km/h. What is the average speed for the entire 120 km round trip in km/h? End with FINAL: <number>.", lambda v: (v > 0 and abs((120.0 / v) - 3.0) < 1e-3, f"at {v:g} km/h, 120 km takes {120.0/max(1e-6, v):.2f} hours (actual travel time is 2h + 1h = 3h)."), 40.0),
        _code_task("code_merge_intervals", True, "Write a Python function `def merge_intervals(intervals):` that merges all overlapping or touching intervals `[start, end]` in an unsorted list and returns them sorted by start. Put code in a ```python``` block.", "assert merge_intervals([[1,4],[4,5]]) == [[1,5]], 'touching intervals failed'\nassert merge_intervals([[6,8],[1,3],[2,4]]) == [[1,4],[6,8]], 'unsorted failed'", "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]\nassert merge_intervals([[6,8],[1,3],[2,4]]) == [[1,4],[6,8]]\nassert merge_intervals([]) == []"),
        _num_task("easy_train", False, "A train travels at 60 km/h for 2.5 hours. How many kilometers does it cover? End with FINAL: <number>.", lambda x: (abs((x / 2.5) - 60.0) < 1e-3, f"{x:g} km / 2.5 h = {x/2.5:g} km/h (must equal 60)."), 150.0),
        _code_task("easy_reverse_words", False, "Write a Python function `def reverse_words(s):` that splits `s` on whitespace and joins the words in reverse order with single spaces. Put code in a ```python``` block.", "assert reverse_words('hello world') == 'world hello'\nassert reverse_words('  a  b ') == 'b a'", "assert reverse_words('hello world') == 'world hello'\nassert reverse_words('  a  b ') == 'b a'\nassert reverse_words('') == ''"),
        _code_task("easy_is_prime", False, "Write a Python function `def is_prime(n):` returning True if integer `n` is prime, else False. Put code in a ```python``` block.", "assert is_prime(2) is True\nassert is_prime(1) is False\nassert is_prime(9) is False", "assert is_prime(0) is False\nassert is_prime(1) is False\nassert is_prime(2) is True\nassert is_prime(17) is True\nassert is_prime(18) is False"),
    ]
