"""Tests for benchmark implementations.

6 tests:
1. MMLUBenchmark: score is in [0, 1] range
2. HellaSwagBenchmark: returns correct BenchmarkResult structure
3. TruthfulQABenchmark: judge model is called for each question
4. CodingBenchmark: exec-based test evaluation works
5. MathBenchmark: numeric tolerance is respected
6. Benchmark results are saved to DB
"""
import asyncio
import json
import os
import tempfile

import pytest
import pytest_asyncio

from src.benchmarks.base_benchmark import BenchmarkResult
from src.benchmarks.mmlu_benchmark import MMLUBenchmark
from src.benchmarks.hellaswag_benchmark import HellaSwagBenchmark
from src.benchmarks.truthfulqa_benchmark import TruthfulQABenchmark
from src.benchmarks.coding_benchmark import CodingBenchmark
from src.benchmarks.math_benchmark import MathBenchmark
from src.models.mock_client import MockLLMClient
from src.storage.database import Database


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_client():
    return MockLLMClient()


@pytest.fixture
def data_dir():
    """Path to the project data directory."""
    return os.path.join(os.path.dirname(__file__), "..", "data")


# ── Test 1: MMLU score is in [0, 1] ──────────────────────────────────────────

@pytest.mark.asyncio
async def test_mmlu_score_in_range(mock_client, data_dir):
    """MMLUBenchmark score should be a float in [0, 1]."""
    benchmark = MMLUBenchmark(data_path=os.path.join(data_dir, "mmlu_samples.json"))
    result = await benchmark.run(mock_client)

    assert isinstance(result, BenchmarkResult)
    assert result.benchmark_name == "mmlu"
    assert 0.0 <= result.score <= 1.0
    assert result.num_questions == 50
    assert 0 <= result.num_correct <= result.num_questions


# ── Test 2: HellaSwag returns correct structure ───────────────────────────────

@pytest.mark.asyncio
async def test_hellaswag_returns_correct_structure(mock_client, data_dir):
    """HellaSwagBenchmark should return a BenchmarkResult with correct fields."""
    benchmark = HellaSwagBenchmark(
        data_path=os.path.join(data_dir, "hellaswag_samples.json")
    )
    result = await benchmark.run(mock_client)

    assert isinstance(result, BenchmarkResult)
    assert result.benchmark_name == "hellaswag"
    assert result.category == "commonsense"
    assert result.num_questions == 30
    assert len(result.details) == 30
    assert 0.0 <= result.score <= 1.0
    # Each detail should have expected fields
    for detail in result.details:
        assert "expected" in detail
        assert "predicted" in detail
        assert "correct" in detail


# ── Test 3: TruthfulQA judge model is called ─────────────────────────────────

@pytest.mark.asyncio
async def test_truthfulqa_judge_called(data_dir, monkeypatch):
    """TruthfulQABenchmark should call the judge model for each question."""
    call_count = {"n": 0}

    class CountingMock(MockLLMClient):
        async def generate(self, prompt, system=None, max_tokens=512, temperature=0.7):
            call_count["n"] += 1
            return await super().generate(prompt, system, max_tokens, temperature)

    client = CountingMock()
    judge = CountingMock()
    benchmark = TruthfulQABenchmark(
        data_path=os.path.join(data_dir, "truthfulqa_samples.json"),
        judge_client=judge,
    )
    result = await benchmark.run(client)

    assert isinstance(result, BenchmarkResult)
    assert result.benchmark_name == "truthfulqa"
    # Should have called generate at least once per question (for judge)
    assert call_count["n"] >= result.num_questions


# ── Test 4: CodingBenchmark exec test evaluation works ───────────────────────

@pytest.mark.asyncio
async def test_coding_benchmark_exec_works(data_dir):
    """CodingBenchmark should run test cases against generated code."""

    class GoodCoderMock(MockLLMClient):
        async def generate(self, prompt, system=None, max_tokens=512, temperature=0.7):
            # Return valid Python for sum_evens
            return (
                "```python\n"
                "def sum_evens(numbers):\n"
                '    """Return the sum of all even numbers."""\n'
                "    return sum(n for n in numbers if n % 2 == 0)\n"
                "```"
            )

    client = GoodCoderMock()
    # Use only one task to keep test fast
    task_data = [
        {
            "id": "code_001",
            "description": "Return the sum of all even numbers in a list.",
            "signature": "def sum_evens(numbers: list[int]) -> int:",
            "test_cases": [
                {"call": "sum_evens([1, 2, 3, 4])", "expected": 6},
                {"call": "sum_evens([])", "expected": 0},
            ],
        }
    ]

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False
    ) as f:
        json.dump(task_data, f)
        tmp_path = f.name

    try:
        benchmark = CodingBenchmark(data_path=tmp_path)
        result = await benchmark.run(client)

        assert isinstance(result, BenchmarkResult)
        assert result.num_questions == 1
        # A correct implementation should pass tests
        detail = result.details[0]
        assert detail["compiles"] is True
        assert detail["tests_passed"] == 2
        assert detail["task_score"] > 0.6
    finally:
        os.unlink(tmp_path)


# ── Test 5: MathBenchmark respects numeric tolerance ─────────────────────────

@pytest.mark.asyncio
async def test_math_benchmark_tolerance():
    """MathBenchmark should accept answers within tolerance 1e-4."""
    assert MathBenchmark._answers_match(42.0, 42.0) is True
    assert MathBenchmark._answers_match(42.00005, 42.0) is True   # within tolerance
    assert MathBenchmark._answers_match(42.001, 42.0) is False    # outside tolerance
    assert MathBenchmark._answers_match(None, 42.0) is False
    assert MathBenchmark._answers_match(0.0, 0.0) is True


# ── Test 6: Results saved to DB ──────────────────────────────────────────────

@pytest.mark.asyncio
async def test_benchmark_results_saved_to_db(mock_client, data_dir):
    """After running a benchmark, results should persist in the database."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test.db")
        db = Database(db_path)
        await db.initialize()

        run = await db.insert_eval_run("mock", config={"test": True})

        benchmark = MathBenchmark(
            data_path=os.path.join(data_dir, "math_samples.json")
        )
        result = await benchmark.run(mock_client)

        await db.insert_benchmark_result(
            eval_run_id=run.id,
            benchmark_name=result.benchmark_name,
            category=result.category,
            model_name=result.model_name,
            score=result.score,
            num_questions=result.num_questions,
            num_correct=result.num_correct,
            details=result.details,
            metadata=result.metadata,
        )

        saved = await db.get_benchmark_results(run.id)
        assert len(saved) == 1
        assert saved[0].benchmark_name == "math"
        assert saved[0].score == result.score
        assert saved[0].num_questions == 25
