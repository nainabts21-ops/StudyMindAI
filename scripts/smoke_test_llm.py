"""
Live Gemini smoke test.
Tests: success, latency, abstractive output, caching, error fallback.
Prints PASS/FAIL for each check. Never logs document text.
"""
import sys, os, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from summarization.llm_client import (
    is_available, summarize_section, _CACHE,
    _extractive_only, _load_key,
)

SOURCE = (
    "This study evaluates three approaches to solving a standard benchmark problem. "
    "The proposed method achieves an accuracy of 94.2 percent on the test set, "
    "compared to 87.1 percent for the baseline approach (p < 0.01, n=1000). "
    "The dataset consists of 50,000 labeled examples collected between 2018 and 2022. "
    "The evaluation metric is F1-score macro-averaged across all classes."
)

results = {}

# 1. Key present
key = _load_key()
results["key_present"] = bool(key)
print(f"[{'PASS' if results['key_present'] else 'FAIL'}] API key present")

# 2. Extractive-only flag OFF by default
results["extractive_flag_off"] = not _extractive_only()
print(f"[{'PASS' if results['extractive_flag_off'] else 'FAIL'}] STUDYMIND_EXTRACTIVE_ONLY=0 by default")

# 3. is_available
avail = is_available()
results["llm_available"] = avail
print(f"[{'PASS' if avail else 'FAIL'}] LLM available")

if not avail:
    print("SKIP remaining tests — LLM not available")
    sys.exit(0)

# 4. Live call — measure latency
t0 = time.time()
response = summarize_section(
    heading="Results",
    heading_path=["Evaluation"],
    section_text=SOURCE,
    doc_type="research_paper",
    strategy_rules=["Attribute claims to the authors.", "Preserve exact numbers."],
    detail_guidance="Exact numeric results must be preserved verbatim.",
)
latency = time.time() - t0
results["call_succeeded"] = bool(response and len(response) > 20)
print(f"[{'PASS' if results['call_succeeded'] else 'FAIL'}] Live call succeeded (latency={latency:.1f}s)")

if response:
    # 5. Abstractive check: response should NOT be a copy of the source
    source_first_60 = SOURCE[:60].lower()
    is_abstractive = source_first_60 not in response.lower()
    results["abstractive"] = is_abstractive
    print(f"[{'PASS' if is_abstractive else 'FAIL'}] Output is abstractive (not verbatim copy)")
    print(f"     Response preview: {response[:200]}")

    # 6. Numbers preserved
    numbers_preserved = "94.2" in response and "87.1" in response
    results["numbers_preserved"] = numbers_preserved
    print(f"[{'PASS' if numbers_preserved else 'WARN'}] Key numbers (94.2, 87.1) preserved in response")

# 7. Cache hit on second call
cache_size_before = len(_CACHE)
t0 = time.time()
response2 = summarize_section(
    heading="Results",
    heading_path=["Evaluation"],
    section_text=SOURCE,
    doc_type="research_paper",
    strategy_rules=["Attribute claims to the authors.", "Preserve exact numbers."],
    detail_guidance="Exact numeric results must be preserved verbatim.",
)
cache_latency = time.time() - t0
cache_hit = cache_latency < 0.1 and response2 == response
results["cache_hit"] = cache_hit
print(f"[{'PASS' if cache_hit else 'FAIL'}] Cache hit on second identical call (latency={cache_latency:.3f}s)")

# 8. No-key fallback
os.environ["GEMINI_API_KEY"] = ""
import importlib, summarization.llm_client as _lc
_lc._API_KEY = None
_lc._CLIENT = None
no_key_result = summarize_section(
    heading="Test",
    heading_path=[],
    section_text="Some text.",
    doc_type="general",
    strategy_rules=[],
)
results["no_key_returns_none"] = no_key_result is None
print(f"[{'PASS' if no_key_result is None else 'FAIL'}] No key → returns None (extractive fallback)")

# 9. Extractive-only flag
os.environ["STUDYMIND_EXTRACTIVE_ONLY"] = "1"
flag_result = _lc._extractive_only()
results["extractive_flag_works"] = flag_result
print(f"[{'PASS' if flag_result else 'FAIL'}] STUDYMIND_EXTRACTIVE_ONLY=1 disables LLM")
os.environ["STUDYMIND_EXTRACTIVE_ONLY"] = "0"

# Summary
passed = sum(1 for v in results.values() if v)
total = len(results)
print(f"\n=== Smoke test: {passed}/{total} passed ===")
