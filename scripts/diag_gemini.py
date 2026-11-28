"""
Gemini diagnostic — focused on three replacement model names.
Never prints any part of the API key.
Writes output to diag_gemini_out.txt (gitignored).
"""
import sys, os, faulthandler, time, json, urllib.request, urllib.error, traceback

_LOG = open("diag_gemini_out.txt", "w", encoding="utf-8")
faulthandler.enable(file=_LOG, all_threads=True)

def log(msg):
    print(msg, flush=True)
    _LOG.write(msg + "\n"); _LOG.flush()

sys.path.insert(0, ".")
log("=== Gemini diagnostic ===")

# Load key
try:
    from dotenv import load_dotenv
    for f in (".env.txt", ".env"):
        if os.path.exists(f):
            load_dotenv(f); break
except ImportError:
    pass
key = os.environ.get("GEMINI_API_KEY", "").strip()
log(f"Key non-empty: {bool(key)}, length: {len(key)}")
if not key:
    log("ERROR: no key"); _LOG.close(); sys.exit(1)

# Three replacement names from the 404 error messages
CANDIDATES = ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.1-pro-preview"]
PROMPT = "Reply with exactly one word: OK"

REST_WINNER = None

# --- REST test: read full body ---
log("\n--- REST generate_content tests ---")
for model in CANDIDATES:
    url = (f"https://generativelanguage.googleapis.com"
           f"/v1beta/models/{model}:generateContent?key={key}")
    payload = json.dumps({"contents":[{"parts":[{"text": PROMPT}]}]}).encode()
    req = urllib.request.Request(url, data=payload, method="POST",
        headers={"Content-Type":"application/json","User-Agent":"StudyMindAI/1.0"})
    t0 = time.time()
    try:
        chunks = []
        with urllib.request.urlopen(req, timeout=30) as r:
            while True:
                chunk = r.read(8192)
                if not chunk: break
                chunks.append(chunk)
        body = b"".join(chunks).decode()
        elapsed = time.time() - t0
        data = json.loads(body)
        text = (data.get("candidates",[{}])[0]
                    .get("content",{}).get("parts",[{}])[0].get("text",""))
        log(f"  [{model}] REST OK ({elapsed:.1f}s): {repr(text[:60])}")
        REST_WINNER = model
        break
    except urllib.error.HTTPError as e:
        body = e.read(2000).decode(errors="replace")
        # Redact key from error body just in case
        body = body.replace(key, "[KEY]")
        code = e.code
        # Extract suggested replacement if present
        import re
        suggested = re.search(r'use models/([\w.-]+)', body)
        suggestion = suggested.group(1) if suggested else "none"
        log(f"  [{model}] HTTP {code} (suggested: {suggestion}): {body[:200]}")
        if code == 429:
            log(f"  [{model}] QUOTA/RATE LIMIT — model name is valid, retry later")
            REST_WINNER = model; break
    except Exception as e:
        log(f"  [{model}] FAILED ({time.time()-t0:.1f}s): {type(e).__name__}: {str(e)[:150]}")

log(f"\nREST winner: {REST_WINNER}")

if not REST_WINNER:
    log("No REST candidate worked. Check key billing/quota. Cannot proceed to SDK test.")
    _LOG.close(); sys.exit(0)

# --- SDK test with corrected timeout (MILLISECONDS) ---
log("\n--- SDK test ---")
try:
    import google.genai as genai
    log(f"google.genai version: {genai.__version__}")

    # HttpOptions timeout is in MILLISECONDS in google-genai
    TIMEOUT_MS = 60000  # 60 seconds in milliseconds
    try:
        from google.genai.types import HttpOptions
        client = genai.Client(api_key=key, http_options=HttpOptions(timeout=TIMEOUT_MS))
        log(f"Client created with HttpOptions(timeout={TIMEOUT_MS}ms)")
    except Exception as e:
        log(f"HttpOptions failed ({e}), plain client")
        client = genai.Client(api_key=key)

    t0 = time.time()
    resp = client.models.generate_content(model=REST_WINNER, contents=PROMPT)
    elapsed = time.time() - t0
    text = resp.text if resp.text else "(empty)"
    log(f"SDK OK ({elapsed:.1f}s) model={REST_WINNER}: {repr(text[:80])}")

    # Second call — should hit cache in llm_client
    log("\n--- Cache test via llm_client.summarize_section ---")
    from summarization.llm_client import summarize_section, _CACHE
    os.environ["GEMINI_MODEL"] = REST_WINNER

    SOURCE = ("The evaluation was conducted on a standard benchmark. "
              "The proposed method achieved 94.2% accuracy, outperforming the "
              "baseline by 7.1 percentage points (p<0.01, n=1000, 2018-2022).")
    cache_before = len(_CACHE)
    t0 = time.time()
    r1 = summarize_section("Results", [], SOURCE, "research_paper",
                           ["Preserve exact numbers."], "Exact results needed.")
    t1 = time.time() - t0
    log(f"First call ({t1:.1f}s): {'OK' if r1 else 'None/failed'}")
    if r1:
        copied = SOURCE[:50].lower() in r1.lower()
        log(f"  Abstractive (not verbatim copy): {not copied}")
        log(f"  Response preview: {r1[:200]}")

    cache_after = len(_CACHE)
    t0 = time.time()
    r2 = summarize_section("Results", [], SOURCE, "research_paper",
                           ["Preserve exact numbers."], "Exact results needed.")
    t2 = time.time() - t0
    cache_hit = (len(_CACHE) == cache_after) and t2 < 0.5
    log(f"Second call ({t2:.3f}s): cache_hit={cache_hit}")

except Exception as e:
    log(f"SDK section error: {type(e).__name__}: {str(e)[:300]}")
    log(traceback.format_exc()[:500])

log("\n=== done ===")
_LOG.close()
