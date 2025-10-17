"""
PTA Finder — single-file Flask app for Replit

What it does
- Takes PTA name + city + state
- Uses Brave Search API to fetch top results
- Fetches each candidate page (with httpx)
- Uses OpenAI to score which URL is the "official" PTA page
- Returns the best match + alternates

How to run on Replit
1) Create two Secrets (left sidebar → 🔑 Secrets):
   - BRAVE_API_KEY = your_brave_key
   - OPENAI_API_KEY = your_openai_key
2) Add a Poetry/requirements file with:
   flask
   httpx
   openai>=1.30.0
   beautifulsoup4
3) Click "Run". Replit will start the Flask server and open the webview.

Notes
- You can switch to FastAPI easily; Flask keeps this to one file.
- This is an MVP: add caching/persistence if you plan to batch thousands of PTAs.
"""
from __future__ import annotations

import os
import re
import time
import json
from typing import List, Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx
from flask import Flask, request, jsonify, render_template_string
from bs4 import BeautifulSoup
from openai import OpenAI

# -----------------------------
# Config & clients
# -----------------------------
def get_brave_key() -> str:
    return (os.environ.get("BRAVE_API_KEY") or "").strip()

OPENAI_API_KEY = (os.environ.get("OPENAI_API_KEY") or "").strip()

# Validate env at startup (reads fresh via getter)
if not get_brave_key():
    raise RuntimeError("Missing BRAVE_API_KEY secret. Add it in Replit → Secrets.")
if not OPENAI_API_KEY:
    raise RuntimeError("Missing OPENAI_API_KEY secret. Add it in Replit → Secrets.")


app = Flask(__name__)

openai_client = OpenAI(api_key=OPENAI_API_KEY)

HTTP_TIMEOUT = 15.0
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

MAX_BATCH_WORKERS = max(1, min(int(os.environ.get("PTA_MAX_BATCH_WORKERS", "5")), 10))

# Simple in-memory cache (MVP)
search_cache: Dict[str, Any] = {}
page_cache: Dict[str, str] = {}

# -----------------------------
# Helpers: search, fetch, score
# -----------------------------

def brave_search(query: str, count: int = 8) -> List[Dict[str, Any]]:
    """Query Brave Web Search API and return result items. Raises on HTTP errors."""
    cache_key = f"brave::{query}::{count}"
    if cache_key in search_cache:
        return search_cache[cache_key]

    url = "https://api.search.brave.com/res/v1/web/search"
    headers = {
        "X-Subscription-Token": get_brave_key(),
        "Accept": "application/json",
        "User-Agent": USER_AGENT,
    }

    params = {"q": query, "count": count, "safesearch": "off"}
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT, headers=headers) as client:
            r = client.get(url, params=params)
            body = r.text
            if r.status_code != 200:
                raise RuntimeError(f"Brave HTTP {r.status_code}: {body[:300]}")
            data = r.json()
    except Exception as e:
        raise RuntimeError(f"Brave request failed for '{query}': {e}")

    items = (data.get("web") or {}).get("results", []) or []
    if not items and isinstance(data, dict) and "results" in data:
        items = data.get("results") or []

    out = []
    for it in items:
        out.append({
            "url": it.get("url"),
            "title": it.get("title"),
            "description": it.get("description"),
        })

    search_cache[cache_key] = out
    return out


def fetch_page_text(url: str) -> str:
    """Fetch a URL and return simplified visible text (limited length)."""
    if url in page_cache:
        return page_cache[url]

    try:
        with httpx.Client(timeout=HTTP_TIMEOUT, headers={"User-Agent": USER_AGENT}) as client:
            resp = client.get(url, follow_redirects=True)
            resp.raise_for_status()
            html = resp.text
    except Exception:
        page_cache[url] = ""
        return ""

    soup = BeautifulSoup(html, "html.parser")

    # Drop common noisy elements
    for sel in ["script", "style", "noscript", "svg", "nav", "footer", "header", "form"]:
        for tag in soup.select(sel):
            tag.decompose()

    text = soup.get_text(" ")
    # Condense whitespace
    text = re.sub(r"\s+", " ", text).strip()
    # Cap to avoid huge prompts
    text = text[:8000]

    page_cache[url] = text
    return text


def score_candidates(
    school: str,
    city: str,
    state: str,
    candidates: List[Dict[str, Any]],
    model: str = "gpt-4o-mini"
) -> List[Dict[str, Any]]:
    """Use OpenAI to score how likely each URL is the official PTA page."""
    instructions = f"""
You are verifying official PTA/PTSA pages.
Given a school name, city, and US state, score each candidate URL from 0–100.

Rules of thumb:
- Strong matches: pages on the school's official domain (e.g., *.k12.*, district domains), subpages titled PTA/PTSA/Parent-Teacher Association, or a clearly matching Facebook Page for the PTA.
- Accept official PTA websites (custom domains) if they name the school + city/state.
- Avoid general directories, news articles, unrelated Facebook groups, or stale PTO/PTA posts that don't belong to the school.

Output strictly as JSON array of objects: [{{"url": str, "score": int, "reason": str}}]
"""

    query_context = {
        "school": school,
        "city": city,
        "state": state,
        "candidates": [],
    }

    # Build content for model (title/desc + first chars of body text)
    for c in candidates:
        url = c.get("url") or ""
        title = c.get("title") or ""
        desc = c.get("description") or ""
        body = fetch_page_text(url)
        query_context["candidates"].append({
            "url": url,
            "title": title,
            "description": desc,
            "snippet": body[:1200],  # keep tight
        })

    messages = [
        {"role": "system", "content": instructions},
        {"role": "user", "content": json.dumps(query_context)},
    ]

    try:
        resp = openai_client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.0,
            response_format={"type": "json_object"}
        )
        content = resp.choices[0].message.content
        # Expect a JSON object with a key we control; allow array too
        try:
            parsed = json.loads(content)
            if isinstance(parsed, dict) and "results" in parsed:
                results = parsed["results"]
            elif isinstance(parsed, list):
                results = parsed
            else:
                # try fallback key-less array under any
                results = parsed.get("data") if isinstance(parsed, dict) else []
        except json.JSONDecodeError:
            results = []
    except Exception:
        results = []

    # Normalize
    out = []
    for r in results or []:
        url = r.get("url") if isinstance(r, dict) else None
        score = r.get("score") if isinstance(r, dict) else None
        reason = r.get("reason") if isinstance(r, dict) else None
        if url and isinstance(score, (int, float)):
            out.append({"url": url, "score": int(score), "reason": reason or ""})

    # Fallback heuristic if model failed
    if not out:
        for c in candidates:
            url = (c.get("url") or "").lower()
            heuristic = 0
            if ".k12." in url or "school" in url or "district" in url:
                heuristic += 60
            if any(x in url for x in ["/pta", "/ptsa", "parent-teacher", "parent_teacher"]):
                heuristic += 25
            if "facebook.com" in url and any(x in url for x in ["pta", "ptsa"]):
                heuristic += 50
            out.append({"url": c.get("url"), "score": heuristic, "reason": "heuristic"})

    # Sort desc by score
    out.sort(key=lambda x: x["score"], reverse=True)
    return out


# -----------------------------
# Web app
# -----------------------------
INDEX_HTML = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>PTA Finder</title>
  <style>
    body { font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial; margin: 2rem; }
    .card { border: 1px solid #e5e7eb; border-radius: 12px; padding: 1rem; margin-top: 1rem; box-shadow: 0 1px 3px rgba(0,0,0,.05); }
    label { display:block; margin:.5rem 0 .25rem; }
    input { width: 100%; padding:.6rem .7rem; border:1px solid #d1d5db; border-radius:10px; }
    button { margin-top: 1rem; padding:.7rem 1rem; border:0; border-radius: 10px; background:#111827; color:#fff; cursor:pointer; }
    button:disabled { opacity: .6; cursor: not-allowed; }
    .row { display:grid; grid-template-columns: 1fr 1fr 1fr; gap: .75rem; }
    .muted { color:#6b7280; font-size:.9rem; }
    .small { font-size:.9rem; }
    .result-url { font-weight:600; }
    .alt { font-size:.95rem; }
    .badge { display:inline-block; background:#eef2ff; color:#3730a3; padding:.15rem .5rem; border-radius:999px; font-size:.75rem; margin-left:.5rem; }
    .err { color:#b91c1c; }
  </style>
</head>
<body>
  <h1>PTA Finder</h1>
  <p class="muted">Find the official PTA/PTSA page for a school (school site, PTA site, or Facebook Page).</p>

  <div class="card">
    <div class="row">
      <div>
        <label>PTA / School Name</label>
        <input id="school" placeholder="e.g., Lincoln High School PTA" />
      </div>
      <div>
        <label>City</label>
        <input id="city" placeholder="e.g., San Jose" />
      </div>
      <div>
        <label>State (2‑letter)</label>
        <input id="state" placeholder="e.g., CA" maxlength="2" />
      </div>
    </div>
    <button id="go">Find PTA Page</button>
    <div id="err" class="err"></div>
  </div>

  <div id="output"></div>

  <script>
    const btn = document.getElementById('go');
    const out = document.getElementById('output');
    const err = document.getElementById('err');

    btn.onclick = async () => {
      err.textContent = '';
      out.innerHTML = '';
      btn.disabled = true; btn.textContent = 'Searching…';

      const school = document.getElementById('school').value.trim();
      const city = document.getElementById('city').value.trim();
      const state = document.getElementById('state').value.trim();
      if (!school || !city || !state) {
        err.textContent = 'Please fill all fields.'; btn.disabled = false; btn.textContent = 'Find PTA Page'; return;
      }

      try {
        const res = await fetch('/api/find', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ school, city, state })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Request failed');

        const best = data.best;
        const alts = data.alternates || [];

        const wrap = document.createElement('div');
        wrap.className = 'card';

        if (best) {
          wrap.innerHTML = `
            <div class="small">Best match</div>
            <div class="result-url"><a href="${best.url}" target="_blank" rel="noopener">${best.url}</a>
              <span class="badge">score ${best.score}</span>
            </div>
            <div class="muted">${best.reason || ''}</div>
          `;
        } else {
          wrap.innerHTML = `<div>No definitive match found. See alternates below.</div>`;
        }

        if (alts.length) {
          const altList = document.createElement('div');
          altList.style.marginTop = '1rem';
          altList.innerHTML = '<div class="small">Alternates</div>' + alts.map(a => `
            <div class="alt">• <a href="${a.url}" target="_blank" rel="noopener">${a.url}</a>
              <span class="badge">${a.score}</span>
            </div>`).join('');
          wrap.appendChild(altList);
        }
        out.appendChild(wrap);
      } catch (e) {
        err.textContent = e.message;
      } finally {
        btn.disabled = false; btn.textContent = 'Find PTA Page';
      }
    };
  </script>
</body>
</html>
"""


@app.get("/")
def index():
    return render_template_string(INDEX_HTML)


def run_pta_lookup(school: str, city: str, state: str) -> Dict[str, Any]:
    """Core lookup logic shared by single + batch endpoints."""
    school = (school or "").strip()
    city = (city or "").strip()
    state = (state or "").strip()

    if not (school and city and state and len(state) == 2):
        raise ValueError("Provide school/PTA name, city, and 2-letter state.")

    state = state.upper()

    queries = [
        f"{school} {city} {state} PTA",
        f"{school} {city} {state} PTSA",
        f"{school} {city} {state} Parent Teacher Association",
    ]

    seen = {}
    candidates: List[Dict[str, Any]] = []

    for q in queries:
        try:
            results = brave_search(q, count=8)
            for r in results:
                url = (r.get("url") or "").strip()
                if not url or url in seen:
                    continue
                seen[url] = True
                candidates.append(r)
        except Exception:
            continue

    if not candidates:
        raise LookupError("No candidate results found from search.")

    scored = score_candidates(school, city, state, candidates)

    BEST_THRESHOLD = 70
    best = scored[0] if scored and scored[0]["score"] >= BEST_THRESHOLD else None
    alternates = scored[1:5] if scored else []

    return {
        "ok": True,
        "query": {"school": school, "city": city, "state": state},
        "best": best,
        "alternates": alternates,
        "total_considered": len(candidates),
    }


def _batch_worker(item: Dict[str, Any]) -> Dict[str, Any]:
    school = (item.get("school") if isinstance(item, dict) else "") or ""
    city = (item.get("city") if isinstance(item, dict) else "") or ""
    state = (item.get("state") if isinstance(item, dict) else "") or ""
    try:
        return run_pta_lookup(school, city, state)
    except ValueError as e:
        return {
            "ok": False,
            "query": {"school": school.strip(), "city": city.strip(), "state": state.strip()},
            "error": str(e),
            "status": 400,
        }
    except LookupError as e:
        return {
            "ok": False,
            "query": {"school": school.strip(), "city": city.strip(), "state": state.strip()},
            "error": str(e),
            "status": 404,
        }
    except Exception as e:
        return {
            "ok": False,
            "query": {"school": school.strip(), "city": city.strip(), "state": state.strip()},
            "error": f"Lookup failed: {e}",
            "status": 500,
        }


@app.post("/api/find")
def api_find():
    data = request.get_json(force=True, silent=True) or {}
    try:
        result = run_pta_lookup(data.get("school"), data.get("city"), data.get("state"))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except LookupError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        return jsonify({"error": f"Lookup failed: {e}"}), 500

    return jsonify(result)


@app.post("/api/batch_find")
def api_batch_find():
    data = request.get_json(force=True, silent=True) or {}
    ptas = []
    if isinstance(data, dict):
        ptas = data.get("ptas") or data.get("queries") or []
    elif isinstance(data, list):
        ptas = data

    if not isinstance(ptas, list) or not ptas:
        return jsonify({"error": "Provide a non-empty 'ptas' list with school, city, state."}), 400

    results: List[Optional[Dict[str, Any]]] = [None] * len(ptas)
    max_workers = min(len(ptas), MAX_BATCH_WORKERS)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(_batch_worker, item): idx for idx, item in enumerate(ptas)
        }
        for future in as_completed(future_map):
            idx = future_map[future]
            try:
                results[idx] = future.result()
            except Exception as e:
                item = ptas[idx] if isinstance(idx, int) else {}
                school = (item.get("school") if isinstance(item, dict) else "") or ""
                city = (item.get("city") if isinstance(item, dict) else "") or ""
                state = (item.get("state") if isinstance(item, dict) else "") or ""
                results[idx] = {
                    "ok": False,
                    "query": {"school": school.strip(), "city": city.strip(), "state": state.strip()},
                    "error": f"Lookup failed: {e}",
                    "status": 500,
                }

    success = sum(1 for r in results if r and r.get("ok"))
    failure = sum(1 for r in results if not (r and r.get("ok")))

    return jsonify({
        "count": len(ptas),
        "success": success,
        "failed": failure,
        "max_workers": max_workers,
        "results": results,
    })


@app.get("/api/ping_brave")
def ping_brave():
    q = request.args.get("q", "Lincoln High School PTA San Jose CA")
    try:
        out = brave_search(q, count=3)
        return jsonify({"ok": True, "query": q, "results": out})
    except Exception as e:
        return jsonify({"ok": False, "query": q, "error": str(e)}), 502

@app.get("/api/keycheck")
def keycheck():
    k = get_brave_key()
    return jsonify({"len": len(k), "ends_with": (k[-6:] if k else None)})


if __name__ == "__main__":
    # For Replit, bind to 0.0.0.0 and use PORT env if provided
    port = int(os.environ.get("PORT", "8080"))
    app.run(host="0.0.0.0", port=port, debug=True)
