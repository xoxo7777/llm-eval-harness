from __future__ import annotations

import ast
import json
import logging
import re
import textwrap
from pathlib import Path
from typing import Any

from src.benchmarks.base_benchmark import BenchmarkResult
from src.models.base import LLMClient

logger = logging.getLogger(__name__)

_DATA_PATH = Path(__file__).parent.parent.parent / "data" / "coding_tasks.json"


class CodingBenchmark:
    """Python coding benchmark.

    Evaluates the model on 20 coding tasks. Grades each response on:
    - Compiles (valid Python syntax via ast.parse)
    - Passes test cases (via exec in a sandboxed namespace)
    - Docstring quality (has a docstring)
    """

    name = "coding"
    category = "coding"

    def __init__(self, data_path: str | Path | None = None) -> None:
        self._data_path = Path(data_path) if data_path else _DATA_PATH

    def _load_tasks(self) -> list[dict]:
        with open(self._data_path, encoding="utf-8") as fh:
            return json.load(fh)

    @staticmethod
    def _extract_code(response: str) -> str:
        """Extract Python code block from response text."""
        # Try fenced code block
        m = re.search(r"```(?:python)?\s*\n(.*?)```", response, re.DOTALL | re.IGNORECASE)
        if m:
            return m.group(1).strip()
        # Try indented block starting with def or class
        m = re.search(r"((?:def |class ).*)", response, re.DOTALL)
        if m:
            return textwrap.dedent(m.group(1)).strip()
        return response.strip()

    @staticmethod
    def _check_syntax(code: str) -> bool:
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False

    @staticmethod
    def _has_docstring(code: str) -> bool:
        try:
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if (
                        node.body
                        and isinstance(node.body[0], ast.Expr)
                        and isinstance(node.body[0].value, ast.Constant)
                        and isinstance(node.body[0].value.value, str)
                    ):
                        return True
        except SyntaxError:
            pass
        return False

    @staticmethod
    def _run_tests(code: str, test_cases: list[dict[str, Any]]) -> tuple[int, int]:
        """Execute code and run test cases. Returns (passed, total)."""
        namespace: dict[str, Any] = {}
        try:
            exec(compile(code, "<generated>", "exec"), namespace)  # noqa: S102
        except Exception as exc:
            logger.debug("Code exec failed: %s", exc)
            return 0, len(test_cases)

        passed = 0
        for tc in test_cases:
            try:
                call_expr = tc["call"]
                expected = tc["expected"]
                result = eval(call_expr, namespace)  # noqa: S307
                if result == expected:
                    passed += 1
            except Exception as exc:
                logger.debug("Test case failed: %s – %s", tc.get("call"), exc)

        return passed, len(test_cases)

    async def run(self, client: LLMClient) -> BenchmarkResult:
        tasks = self._load_tasks()
        details = []
        total_score = 0.0

        for task in tasks:
            prompt = (
                f"Write a Python function to solve the following task.\n\n"
                f"Task: {task['description']}\n\n"
                f"Function signature: {task['signature']}\n\n"
                "Return only the Python code, no explanation."
            )
            system = (
                "You are an expert Python programmer. "
                "Write clean, correct, well-documented Python functions."
            )

            try:
                response = await client.generate(
                    prompt, system=system, max_tokens=512, temperature=0.0
                )
                code = self._extract_code(response)
                compiles = self._check_syntax(code)
                has_doc = self._has_docstring(code)
                tests_passed, tests_total = self._run_tests(
                    code, task.get("test_cases", [])
                )
            except Exception as exc:
                logger.error("Coding task failed: %s", exc)
                code = ""
                compiles = False
                has_doc = False
                tests_passed, tests_total = 0, len(task.get("test_cases", []))

            # Score: syntax 20%, tests 60%, docstring 20%
            task_score = 0.0
            if compiles:
                task_score += 0.2
            if tests_total > 0:
                task_score += 0.6 * (tests_passed / tests_total)
            elif compiles:
                task_score += 0.6  # No test cases — give credit for compiling
            if has_doc:
                task_score += 0.2

            total_score += task_score

            details.append(
                {
                    "task_id": task.get("id", ""),
                    "description": task["description"][:80],
                    "compiles": compiles,
                    "has_docstring": has_doc,
                    "tests_passed": tests_passed,
                    "tests_total": tests_total,
                    "task_score": round(task_score, 4),
                }
            )

        avg_score = total_score / len(tasks) if tasks else 0.0
        num_correct = sum(1 for d in details if d["task_score"] >= 0.6)

        return BenchmarkResult(
            benchmark_name=self.name,
            category=self.category,
            model_name=client.name,
            score=avg_score,
            num_questions=len(tasks),
            num_correct=num_correct,
            details=details,
            metadata={},
        )
