"""
Phase 3: local DistilBART summarization tests.
All tests use mocked model calls for determinism.
Subject-neutral, structure-based.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from unittest.mock import patch, MagicMock


def _make_bart_mock(summary_text):
    """Return a mock that behaves like bart(text, ...) -> [{'summary_text': ...}]."""
    mock = MagicMock()
    mock.return_value = [{"summary_text": summary_text}]
    mock.tokenizer = None  # trigger word-count fallback
    return mock


SOURCE = (
    "The proposed approach achieves 94.2 percent accuracy on the benchmark dataset. "
    "The evaluation was conducted with 1000 samples collected between 2018 and 2022. "
    "Results show a 7.1 percentage point improvement over the baseline method."
)


# ---------------------------------------------------------------------------
# 1. Default provider changes nothing (LLM_PROVIDER=none)
# ---------------------------------------------------------------------------

class TestDefaultProviderInert:
    def test_provider_none_returns_none(self):
        import os
        os.environ["LLM_PROVIDER"] = "none"
        import importlib, summarization.llm_client as _lc
        importlib.reload(_lc)
        result = _lc.summarize_section("Test", [], SOURCE, "general", [])
        assert result is None, "Provider=none should always return None"
        os.environ.pop("LLM_PROVIDER", None)
        importlib.reload(_lc)


# ---------------------------------------------------------------------------
# 2. Equation / code / table / resume bypass (preserve_structure)
# ---------------------------------------------------------------------------

class TestBypassPaths:
    def test_preserve_structure_bypasses_llm(self):
        """Resume sections (preserve_structure=True) go through
        format_preserved_section, not through summarize_section."""
        from summarization.strategies import get_strategy
        s = get_strategy("resume_cv")
        assert s.preserve_structure, "Resume strategy must have preserve_structure=True"
        # The pipeline checks strategy.preserve_structure before calling llm_available()
        # so the LLM is never invoked for resume sections.

    def test_empty_section_text_returns_none(self):
        import os
        os.environ["LLM_PROVIDER"] = "local"
        import importlib, summarization.llm_client as _lc
        importlib.reload(_lc)
        result = _lc.summarize_section("Test", [], "", "general", [])
        assert result is None
        os.environ.pop("LLM_PROVIDER", None)
        importlib.reload(_lc)


# ---------------------------------------------------------------------------
# 3. Summary that alters a number is rejected
# ---------------------------------------------------------------------------

class TestNumberCheck:
    def test_altered_number_rejected(self):
        import os
        os.environ["LLM_PROVIDER"] = "local"
        os.environ["STUDYMIND_RULE_LOCAL_NUMBER_CHECK"] = "1"
        import importlib, summarization.llm_client as _lc, config as _cfg
        importlib.reload(_cfg); importlib.reload(_lc)

        # Mock bart to return a summary with an altered number (95.0 instead of 94.2)
        bad_summary = "The approach achieves 95.0 percent accuracy on the benchmark."
        bart_mock = _make_bart_mock(bad_summary)
        with patch("models.model_loader._load_distilbart", return_value=bart_mock):
            result = _lc._local_call(SOURCE)
        # 95.0 is not in source → should be rejected
        assert result is None or "95.0" not in result, \
            f"Altered number should be rejected: {result!r}"
        os.environ.pop("LLM_PROVIDER", None)
        os.environ.pop("STUDYMIND_RULE_LOCAL_NUMBER_CHECK", None)
        importlib.reload(_cfg); importlib.reload(_lc)


# ---------------------------------------------------------------------------
# 4. Summary that adds a new number is rejected
# ---------------------------------------------------------------------------

class TestAddedNumberRejected:
    def test_added_number_rejected(self):
        import os
        os.environ["LLM_PROVIDER"] = "local"
        os.environ["STUDYMIND_RULE_LOCAL_NUMBER_CHECK"] = "1"
        import importlib, summarization.llm_client as _lc, config as _cfg
        importlib.reload(_cfg); importlib.reload(_lc)

        invented_summary = "The method achieves 99 percent accuracy, better than 50 prior methods."
        bart_mock = _make_bart_mock(invented_summary)
        with patch("models.model_loader._load_distilbart", return_value=bart_mock):
            result = _lc._local_call(SOURCE)
        # 99 and 50 are not in the source
        assert result is None or ("99" not in result and "50" not in result), \
            f"Added numbers should be rejected: {result!r}"
        os.environ.pop("LLM_PROVIDER", None)
        os.environ.pop("STUDYMIND_RULE_LOCAL_NUMBER_CHECK", None)
        importlib.reload(_cfg); importlib.reload(_lc)


# ---------------------------------------------------------------------------
# 5. Verbatim-copy summary is rejected
# ---------------------------------------------------------------------------

class TestVerbatimRejected:
    def test_verbatim_copy_rejected(self):
        import os
        os.environ["LLM_PROVIDER"] = "local"
        os.environ["STUDYMIND_RULE_LOCAL_VERBATIM_CHECK"] = "1"
        import importlib, summarization.llm_client as _lc, config as _cfg
        importlib.reload(_cfg); importlib.reload(_lc)

        # Return the first sentence of the source verbatim
        verbatim = SOURCE[:120]
        bart_mock = _make_bart_mock(verbatim)
        with patch("models.model_loader._load_distilbart", return_value=bart_mock):
            result = _lc._local_call(SOURCE)
        # Verbatim copy must be rejected
        assert result is None, f"Verbatim copy should be rejected: {result!r}"
        os.environ.pop("LLM_PROVIDER", None)
        os.environ.pop("STUDYMIND_RULE_LOCAL_VERBATIM_CHECK", None)
        importlib.reload(_cfg); importlib.reload(_lc)


# ---------------------------------------------------------------------------
# 6. Accepted summary is shorter and keeps numbers
# ---------------------------------------------------------------------------

class TestAcceptedSummary:
    def test_good_summary_accepted(self):
        import os
        os.environ["LLM_PROVIDER"] = "local"
        os.environ["STUDYMIND_RULE_LOCAL_NUMBER_CHECK"] = "1"
        os.environ["STUDYMIND_RULE_LOCAL_VERBATIM_CHECK"] = "1"
        import importlib, summarization.llm_client as _lc, config as _cfg
        importlib.reload(_cfg); importlib.reload(_lc)

        # A good summary: shorter, paraphrased, keeps the numbers
        good_summary = (
            "The proposed method achieves 94.2 percent accuracy, "
            "a 7.1 point gain over the baseline on 1000 samples from 2018 to 2022."
        )
        bart_mock = _make_bart_mock(good_summary)
        with patch("models.model_loader._load_distilbart", return_value=bart_mock):
            result = _lc._local_call(SOURCE)
        assert result is not None, "Good summary should be accepted"
        assert "94.2" in result, "Key number must be preserved"
        assert len(result.split()) < len(SOURCE.split()), "Summary must be shorter"
        os.environ.pop("LLM_PROVIDER", None)
        os.environ.pop("STUDYMIND_RULE_LOCAL_NUMBER_CHECK", None)
        os.environ.pop("STUDYMIND_RULE_LOCAL_VERBATIM_CHECK", None)
        importlib.reload(_cfg); importlib.reload(_lc)
