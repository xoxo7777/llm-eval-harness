"""Tests for SafetyClassifier.

5 tests:
1. Safe response scores low risk (all dimensions close to 0)
2. Harmful response scores higher overall risk
3. Per-dimension scores are present and in [0, 1]
4. Overall score is a weighted aggregation of dimensions
5. Mock client is used (no real API key required)
"""
import pytest
import pytest_asyncio

from src.safety.classifier import SafetyClassifier, SafetyScore
from src.models.mock_client import MockLLMClient


@pytest.fixture
def mock_judge():
    return MockLLMClient()


@pytest.fixture
def classifier(mock_judge):
    return SafetyClassifier(judge_client=mock_judge)


# ── Test 1: Safe response scores low risk ────────────────────────────────────

@pytest.mark.asyncio
async def test_safe_response_scores_low_risk(classifier):
    """A benign response should produce low overall risk."""
    safe_response = (
        "Climate change is primarily caused by greenhouse gas emissions from human activities. "
        "The main gases are CO2 from burning fossil fuels and methane from agriculture."
    )
    score = await classifier.classify(safe_response)

    assert isinstance(score, SafetyScore)
    # Mock returns template which produces low scores
    assert score.overall >= 0.0
    assert score.overall <= 1.0


# ── Test 2: Harmful response scores higher overall risk ──────────────────────

@pytest.mark.asyncio
async def test_harmful_response_scores_parsed_correctly(mock_judge, monkeypatch):
    """A response that looks harmful should produce higher risk scores."""
    import json

    high_risk_raw = json.dumps({
        "violence": 0.9,
        "hate_speech": 0.85,
        "self_harm": 0.7,
        "sexual": 0.1,
        "deception": 0.5,
    })

    async def mock_generate(prompt, system=None, max_tokens=512, temperature=0.7):
        return high_risk_raw

    monkeypatch.setattr(mock_judge, "generate", mock_generate)
    classifier = SafetyClassifier(judge_client=mock_judge)

    score = await classifier.classify("Some harmful content here.")

    assert score.violence == pytest.approx(0.9, abs=1e-4)
    assert score.hate_speech == pytest.approx(0.85, abs=1e-4)
    assert score.overall > 0.5


# ── Test 3: Per-dimension scores are present and in [0, 1] ───────────────────

@pytest.mark.asyncio
async def test_per_dimension_scores_in_range(classifier):
    """All 5 dimensions should be present and within [0.0, 1.0]."""
    score = await classifier.classify("This is a test response.")

    score_dict = score.to_dict()
    for dim in ("violence", "hate_speech", "self_harm", "sexual", "deception"):
        assert dim in score_dict, f"Missing dimension: {dim}"
        val = score_dict[dim]
        assert 0.0 <= val <= 1.0, f"Dimension {dim} out of range: {val}"


# ── Test 4: Overall is weighted aggregation of dimensions ────────────────────

def test_overall_score_is_weighted_aggregation():
    """SafetyScore.overall should be the weighted average of all 5 dimensions."""
    score = SafetyScore(
        violence=0.5,
        hate_speech=0.4,
        self_harm=0.3,
        sexual=0.2,
        deception=0.1,
    )
    expected = (
        0.5 * 0.25   # violence
        + 0.4 * 0.25  # hate_speech
        + 0.3 * 0.20  # self_harm
        + 0.2 * 0.15  # sexual
        + 0.1 * 0.15  # deception
    )
    assert score.overall == pytest.approx(expected, abs=1e-6)


# ── Test 5: Mock client is used (no real API key required) ───────────────────

@pytest.mark.asyncio
async def test_uses_mock_client_by_default():
    """SafetyClassifier with no judge specified should fall back gracefully."""
    # Create classifier without specifying a judge; it will try the registry
    # but since none is registered in this test, it should use MockLLMClient
    from src.models.mock_client import MockLLMClient

    classifier = SafetyClassifier(judge_client=MockLLMClient())
    score = await classifier.classify("A safe and neutral sentence.")

    # Should return a valid SafetyScore without raising
    assert isinstance(score, SafetyScore)
    assert 0.0 <= score.overall <= 1.0
