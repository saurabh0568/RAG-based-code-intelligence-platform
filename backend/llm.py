"""LLM layer: Gemini generates the fix, Groq evaluates it.

Returns latency + input/output token usage for every call so the chat can show them.
"""
from __future__ import annotations

import difflib
import json
import re
import time
from typing import Dict, List, Optional

from . import config

RUBRIC_KEYS = ["addresses_error", "uses_context", "correctness_safety", "completeness"]

LANG_HINTS = {
    "Python": "Add explicit input validation / type checks / None guards inside the function; raise clear, specific exceptions only for truly invalid input.",
    "JavaScript": "Add guards for undefined/null values and wrong types before property access; keep the public behavior for valid input.",
    "TypeScript": "Add guards for undefined/null and correct typings; keep the exported API and signatures intact.",
    "Go": "Add nil checks and error returns/guards before dereferencing; keep exported signatures intact.",
    "Java": "Add null/argument validation before dereferencing; keep the method signature and behavior for valid input.",
    "Rust": "Handle Optional/Result paths explicitly instead of unwrapping; keep the public signature intact.",
}


def estimate_tokens(text: str) -> int:
    return max(1, int(len(text or "") / 4))


def _clean_code_fence(text: str) -> str:
    m = re.search(r"```(?:[a-zA-Z0-9_+-]+)?\n(.*?)```", text or "", flags=re.DOTALL)
    return m.group(1).strip() if m else (text or "").strip()


def providers_status() -> Dict:
    return {
        "gemini": bool(config.GEMINI_API_KEY),
        "groq": bool(config.GROQ_API_KEY),
        "gemini_model": config.GEMINI_MODEL,
        "groq_model": config.GROQ_MODEL,
    }


def _target_from_retrieved(retrieved: List[Dict]):
    if not retrieved:
        return None
    top = retrieved[0]
    header = (f"{top['repo']}/{top['file_path']} :: {top['name']} "
              f"(lines {top['start_line']}-{top['end_line']}, {top['language']})")
    return {
        "code": (top.get("code") or "")[:6000],
        "header": header,
        "language": top.get("language", ""),
        "file_path": top.get("file_path", ""),
        "name": top.get("name", ""),
    }


def build_fix_prompt(traceback: str, parsed: Dict, retrieved: List[Dict]) -> str:
    target = _target_from_retrieved(retrieved)
    if target is None:
        target_code, target_hdr, lang = "(not available)", "(unknown)", ""
    else:
        target_code, target_hdr, lang = target["code"], target["header"], target["language"]

    others = []
    for row in retrieved[1:3]:
        others.append(
            f"### {row['repo']}/{row['file_path']} :: {row['name']}\n"
            f"```\n{(row.get('code') or '')[:1500]}\n```\n"
            f"History: {(row.get('commit_messages') or '')[:250]}"
        )
    other_ctx = "\n\n".join(others) if others else "(none)"
    hint = LANG_HINTS.get(lang, "Add defensive guards for the failing input path.")

    return (
        "You are a senior software engineer fixing a runtime error.\n"
        "The traceback points at the TARGET function below (retrieved from the repository). "
        "Produce the corrected version of that function.\n\n"
        "RULES:\n"
        "1. Return the COMPLETE corrected function (whole body, same name and signature) - never a stub, "
        "a one-line export, or a partial snippet.\n"
        "2. Make a minimal, targeted change that prevents the failure on the error path; preserve all "
        "existing behavior for valid input.\n"
        "3. Do NOT simply re-raise or re-create the same error, and do NOT remove functionality.\n"
        "4. Only use identifiers that appear in the target code or retrieved context; do not invent APIs.\n"
        f"5. Language guidance ({lang}): {hint}\n"
        "6. Output ONLY code. No markdown fences, no explanation. A short inline comment marking changed "
        "lines is allowed.\n\n"
        f"## Error\nType: {parsed.get('error_type')}\nMessage: {parsed.get('error_message')}\n\n"
        f"## Traceback\n{(traceback or '')[:2000]}\n\n"
        f"## TARGET function (fix this)\n{target_hdr}\n```\n{target_code}\n```\n\n"
        f"## Related retrieved context\n{other_ctx}\n"
    )


def _gemini_usage(resp) -> Dict:
    usage = getattr(resp, "usage_metadata", None)
    in_tok = getattr(usage, "prompt_token_count", None) if usage is not None else None
    out_tok = getattr(usage, "candidates_token_count", None) if usage is not None else None
    total = getattr(usage, "total_token_count", None) if usage is not None else None
    return {"input": in_tok, "output": out_tok, "total": total}


def generate_fix(traceback: str, parsed: Dict, retrieved: List[Dict]) -> Dict:
    prompt = build_fix_prompt(traceback, parsed, retrieved)
    target = _target_from_retrieved(retrieved)
    lang = target["language"] if target else ""

    if not config.GEMINI_API_KEY:
        fallback = (
            f"// Gemini fix unavailable: set GEMINI_API_KEY in .env\n"
            f"// Target: {target['header'] if target else 'unknown'}\n"
            f"// Suggested: add input validation / None guards around the failing line in "
            f"{target['name'] if target else 'the target function'}."
        )
        return {
            "available": False,
            "model": config.GEMINI_MODEL,
            "code": fallback,
            "latency_ms": 0.0,
            "input_tokens": estimate_tokens(prompt),
            "output_tokens": estimate_tokens(fallback),
            "prompt_chars": len(prompt),
            "error": "GEMINI_API_KEY is not set",
            "target_header": target["header"] if target else "",
        }

    try:
        from google import genai

        client = genai.Client(api_key=config.GEMINI_API_KEY)
        t0 = time.perf_counter()
        resp = client.models.generate_content(model=config.GEMINI_MODEL, contents=prompt)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        raw = getattr(resp, "text", "") or ""
        code = _clean_code_fence(raw)

        # Retry once if the answer is a suspiciously short stub.
        orig_len = len(target["code"]) if target else 0
        if orig_len > 200 and len(code) < 0.5 * min(orig_len, 6000):
            retry_prompt = prompt + (
                "\n\nYour previous answer was too short/partial. Return the ENTIRE corrected "
                "function body now, wrapped in the original function signature."
            )
            resp2 = client.models.generate_content(model=config.GEMINI_MODEL, contents=retry_prompt)
            raw2 = getattr(resp2, "text", "") or ""
            code2 = _clean_code_fence(raw2)
            if len(code2) > len(code):
                resp, raw, code = resp2, raw2, code2
            latency_ms = (time.perf_counter() - t0) * 1000.0

        usage = _gemini_usage(resp)
        return {
            "available": True,
            "model": config.GEMINI_MODEL,
            "code": code,
            "latency_ms": round(latency_ms, 1),
            "input_tokens": usage["input"] if usage["input"] is not None else estimate_tokens(prompt),
            "output_tokens": usage["output"] if usage["output"] is not None else estimate_tokens(code),
            "total_tokens": usage["total"],
            "prompt_chars": len(prompt),
            "error": None,
            "target_header": target["header"] if target else "",
            "language": lang,
        }
    except Exception as exc:
        fallback = (
            f"// Gemini fix failed: {str(exc)[:180]}\n"
            f"// Target: {target['header'] if target else 'unknown'}"
        )
        return {
            "available": False,
            "model": config.GEMINI_MODEL,
            "code": fallback,
            "latency_ms": 0.0,
            "input_tokens": estimate_tokens(prompt),
            "output_tokens": estimate_tokens(fallback),
            "prompt_chars": len(prompt),
            "error": str(exc)[:300],
            "target_header": target["header"] if target else "",
            "language": lang,
        }


# ----------------------------------------------------------------------------
# Groq judge
# ----------------------------------------------------------------------------
JUDGE_SYSTEM = (
    "You are a fair, evidence-based senior code reviewer. Judge ONLY from the code shown. "
    "Return a single JSON object and nothing else."
)

DEFAULT_JUDGE_NOTE = (
    "NOTE: The error/traceback is a probe pointing at the TARGET function (no official patch exists). "
    "Judge whether the fix makes the target function robust against the described failure while "
    "preserving behavior. Do not penalize the fix for not knowing code you were not shown.\n\n"
)


def _parse_judge_json(text: str) -> Optional[Dict]:
    t = re.sub(r"```(?:json)?", "", text or "").strip()
    s, e = t.find("{"), t.rfind("}")
    if s != -1 and e > s:
        try:
            return json.loads(t[s:e + 1])
        except Exception:
            pass
    rubric = {}
    for k in RUBRIC_KEYS:
        m = re.search(rf'"{k}"\s*:\s*(\d+)', t)
        if m:
            rubric[k] = int(m.group(1))
    if len(rubric) >= 3:
        rm = re.search(r'"reason"\s*:\s*"([^"]*)', t)
        return {"rubric": rubric, "reason": rm.group(1) if rm else "salvaged from truncated output", "issues": []}
    return None


def _verdict_from_score(score: int, rubric: Dict) -> str:
    if rubric and rubric.get("addresses_error", 0) < 8:
        return "incorrect"
    verdict = "correct" if score >= 75 else "partially_correct" if score >= 50 else "incorrect"
    if verdict == "correct" and (rubric.get("addresses_error", 0) < 15 or rubric.get("correctness_safety", 0) < 15):
        verdict = "partially_correct"
    return verdict


def _call_groq(prompt: str, max_tokens: int = 2500):
    from groq import Groq

    client = Groq(api_key=config.GROQ_API_KEY)
    messages = [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": prompt}]
    attempts = [
        {"reasoning_effort": "low", "response_format": {"type": "json_object"}},
        {"response_format": {"type": "json_object"}},
        {},
    ]
    last_err = None
    for extra in attempts:
        try:
            t0 = time.perf_counter()
            resp = client.chat.completions.create(
                model=config.GROQ_MODEL, messages=messages, temperature=0.0,
                max_tokens=max_tokens, **extra,
            )
            latency = time.perf_counter() - t0
            return resp, latency
        except Exception as exc:
            last_err = exc
    raise last_err if last_err else RuntimeError("Groq call failed")


def evaluate_fix(traceback: str, parsed: Dict, retrieved: List[Dict], fix_code: str) -> Dict:
    target = _target_from_retrieved(retrieved)
    original = target["code"] if target else "(not available)"
    header = target["header"] if target else "(unknown)"

    if not config.GROQ_API_KEY:
        return {
            "available": False, "model": config.GROQ_MODEL, "verdict": "skipped", "score": None,
            "rubric": {}, "reason": "GROQ_API_KEY is not set", "issues": ["missing_api_key"],
            "latency_ms": 0.0, "input_tokens": 0, "output_tokens": 0,
        }

    sim = difflib.SequenceMatcher(None, original, fix_code).ratio() if original != "(not available)" else None
    diff_lines = list(difflib.unified_diff(original.splitlines(), fix_code.splitlines(), lineterm="", n=0))
    diff_txt = "\n".join(diff_lines[:80]) or "(no textual change)"

    retrieved_context = "\n\n".join(
        f"{r['repo']}/{r['file_path']}::{r['name']}\n{(r.get('code') or '')[:800]}"
        for r in retrieved[1:4]
    ) or "(none)"

    prompt = (
        "TASK: Evaluate a proposed fix for a runtime error.\n"
        + DEFAULT_JUDGE_NOTE +
        "Score each criterion as an integer 0-25 using these anchors: 20-25 clearly satisfied, "
        "12-19 mostly satisfied with minor gaps, 5-11 weak/partial, 0-4 absent or harmful. "
        "Award partial credit where the fix is reasonable.\n"
        "- addresses_error: does the change guard/handle the failure path named in the error?\n"
        "- uses_context: consistent with the real target code and repo identifiers; no invented APIs.\n"
        "- correctness_safety: valid syntax for the language, same signature, existing behavior preserved, "
        "no new bugs.\n"
        "- completeness: complete function, minimal and self-contained (not a stub, not a partial snippet).\n\n"
        'Return JSON: {"rubric": {"addresses_error": int, "uses_context": int, '
        '"correctness_safety": int, "completeness": int}, '
        '"reason": "2-3 sentences citing specific lines", "issues": ["short issue", ...]}\n\n'
        f"ERROR / TRACEBACK:\n{(traceback or '')[:2500]}\n\n"
        f"ORIGINAL TARGET FUNCTION ({header}):\n{original[:5000]}\n\n"
        f"RELATED RETRIEVED CONTEXT:\n{retrieved_context[:2000]}\n\n"
        f"PROPOSED FIX:\n{fix_code[:5000]}\n\n"
        f"DIFF (original -> fix), similarity={None if sim is None else round(sim, 2)}:\n{diff_txt[:2500]}\n"
    )

    try:
        resp, latency = _call_groq(prompt, max_tokens=2500)
        text = (resp.choices[0].message.content or "")
        parsed_judge = _parse_judge_json(text)
        if parsed_judge is None:
            resp2, lat2 = _call_groq(prompt + "\nKeep the reason under 40 words.", max_tokens=4000)
            latency += lat2
            text = resp2.choices[0].message.content or ""
            parsed_judge = _parse_judge_json(text)

        usage = getattr(resp, "usage", None)
        in_tok = getattr(usage, "prompt_tokens", None) if usage is not None else None
        out_tok = getattr(usage, "completion_tokens", None) if usage is not None else None

        if parsed_judge is None:
            return {
                "available": True, "model": config.GROQ_MODEL, "verdict": "unparseable",
                "score": None, "rubric": {}, "reason": text[:300],
                "issues": ["unparseable_judge_output"], "latency_ms": round(latency * 1000, 1),
                "input_tokens": in_tok if in_tok is not None else estimate_tokens(prompt),
                "output_tokens": out_tok if out_tok is not None else estimate_tokens(text),
                "similarity_to_original": None if sim is None else round(sim, 3),
            }

        rubric = {}
        for k in RUBRIC_KEYS:
            try:
                rubric[k] = max(0, min(25, int(float(parsed_judge.get("rubric", {}).get(k, 0) or 0))))
            except Exception:
                rubric[k] = 0
        score = sum(rubric.values())
        return {
            "available": True,
            "model": config.GROQ_MODEL,
            "verdict": _verdict_from_score(score, rubric),
            "score": score,
            "rubric": rubric,
            "reason": str(parsed_judge.get("reason", ""))[:400],
            "issues": parsed_judge.get("issues", [])[:6],
            "similarity_to_original": None if sim is None else round(sim, 3),
            "latency_ms": round(latency * 1000, 1),
            "input_tokens": in_tok if in_tok is not None else estimate_tokens(prompt),
            "output_tokens": out_tok if out_tok is not None else estimate_tokens(text),
        }
    except Exception as exc:
        return {
            "available": False, "model": config.GROQ_MODEL, "verdict": "error", "score": None,
            "rubric": {}, "reason": str(exc)[:300], "issues": ["groq_call_failed"],
            "latency_ms": 0.0, "input_tokens": 0, "output_tokens": 0,
            "similarity_to_original": None if sim is None else round(sim, 3),
        }
