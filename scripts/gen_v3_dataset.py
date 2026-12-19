from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.lir3_support import LIR3_SYSTEM_PROMPT, LIR3_TRAIN_SYSTEM_PROMPT
from llm_ir import IRParseError, IRRuntimeError, IRVerifyError, Interpreter, make_buffered_ext, parse
from llm_ir.parser import ListType, OptType, PrimType, ResType, TypeNode
from llm_ir.v3_compiler import V3CompileError, compile_v3
from llm_ir.v3_format import format_v3
from llm_ir.v3_parser import V3ParseError, parse_v3

# 12 Trainingskategorien (explizit OHNE die 6 Hard-Benchmark-Aufgaben!)
CATEGORIES: list[tuple[str, str]] = [
    ("string_parsing", "String tokenizing, escaping, balanced brackets, RLE, INI/key-value parsing, URL/path normalization"),
    ("list_algorithms", "Sliding windows, two-pointer scans, run-length merging, interval merging, deduplication, binary search"),
    ("map_aggregation", "Frequency counting, grouping, histogram queries, inverted index lookups, sparse vector dot products"),
    ("structs_and_records", "Using T structs internally for coordinates, intervals, fractions, tasks, or 2D grid state"),
    ("enums_and_fsm", "Using E sum types + exhaustive match internally for lexer tokens, AST nodes, or finite state machines"),
    ("error_handling_res", "Strict input validation returning res<T, s>, using ?, ok_or(opt, err)?, and parse_i/parse_f"),
    ("optionals_and_coalesce", "Searching/indexing returning opt<T>, using ??, some/none, last(), map lookups"),
    ("recursion_and_dp", "Memoized DP with maps, recursive descent over simple nested lists/trees encoded as strings, coin change, edit distance"),
    ("number_theory_and_bits", "GCD/LCM, prime factorization, base conversion, bitwise flag decoding with band/bor/bxor/shl/shr"),
    ("matrix_and_grid", "1D-flattened grid path counting, flood fill / BFS using list queue, cellular automaton steps"),
    ("scheduling_and_sim", "Round-robin CPU queue simulation, rate limiter token bucket, elevator/vending-machine state machine"),
    ("hof_and_transforms", "Pipelines using map/fil/red with top-level helper functions f1/f2"),
]

FORBIDDEN_TOPICS = """\
STRICT ANTI-LEAKAGE RULE — NEVER generate tasks similar to these 6 held-out benchmark tasks:
1. Stack bytecode VM (PUSH/ADD/SUB/DIV/DUP/SWAP/JMP/JZ/HALT)
2. RFC-4180 CSV line parser with double-quoted escaping
3. SemVer range/constraint evaluator (^, ~, >=, <=)
4. Arithmetic expression calculator with operator precedence (+, -, *, /, unary -, parens)
5. DAG longest path with Kahn topological sort / cycle detection
6. LRU cache simulator (GET/PUT/DEL)
"""

TEACHER_SYSTEM = f"""\
You generate high-quality, self-contained programming tasks with BOTH a Python reference implementation and an llm-ir-v0.3 implementation.

{LIR3_SYSTEM_PROMPT}

{FORBIDDEN_TOPICS}

CRITICAL INTERFACE RULES (so our automated equivalence harness can verify every test):
1. Entry function in v0.3 MUST be `fn f0(...) -> R`. Helpers (if any) are `fn f1(...)`, `fn f2(...)`, etc.
2. Parameters of `f0` MUST only use JSON-serializable types: `i`, `f`, `b`, `s`, `[i]`, `[f]`, `[b]`, `[s]` (nested lists like `[[i]]` are also fine).
3. Inside `f0` and helper functions, freely use `T` structs, `E` enums, `{{K:V}}` maps, `opt<T>`, `res<T, s>`, `match`, `??`, `?`, `ok_or(opt, "err")?`, `for`, `while`, recursion.
3b. Syntax traps to avoid: EVERY parameter must have its own `: type` (e.g. `fn f1(x: i, y: i)`, NEVER `fn f1(x, y: i)`). EVERY enum variant in `E` must have `:()` even without fields (e.g. `E t0 {{ 0:(), 1:(), 2:() }}`, NEVER `E t0 {{ 0, 1, 2 }}`). NO trailing commas after `match` arms (end each arm with a newline, never `,`).
4. Return type `R` of `f0` MUST be one of: `i`, `f`, `b`, `s`, `[i]`, `[s]`, `opt<i>`, `opt<s>`, `res<T, s>` (where `T` is `i`, `f`, `b`, `s`, `[i]`, `[s]`, `opt<i>`, or `opt<s>`).
5. Python function MUST be named `solve` taking the exact same positional arguments.
   - If `R` is `res<T, s>`: Python returns `("ok", value)` or `("err", "reason")`.
   - If `R` is `opt<T>`: Python returns `value` or `None`.
   - Integer division in v0.3 truncates toward zero (like `int(a / b)` in Python, NOT `//`).
6. Provide 6 to 8 diverse test cases in `tests` covering normal cases, empty/boundary inputs, and error cases (if `res`).
7. Output a JSON object: {{"tasks": [ {{ "title": str, "description": str, "v3_signature": str, "py_code": str, "v3_code": str, "tests": [ {{"args": [...]}} ] }} ] }}.
"""

_FORBIDDEN_PY_RE = re.compile(
    r"\b(import\s+(os|sys|subprocess|shutil|socket|pathlib|urllib|http|ctypes)|__import__|open\s*\(|eval\s*\(|exec\s*\()"
)


# --- Runtime-Introspection für SumVal (kein Raten von Attributnamen) ---

def _probe_sum_payload_attr() -> str:
    v2 = compile_v3("fn f0() -> res<i, s> { ret ok(42) }", verify_backend=True)
    val = Interpreter(parse(v2), verify=False).call("f0")
    for attr in ("fields", "values", "payload", "args", "val"):
        if hasattr(val, attr):
            raw = getattr(val, attr)
            if raw == (42,) or raw == [42] or raw == 42:
                return attr
    raise RuntimeError(f"Konnte Payload-Attribut von {type(val)!r} ({vars(val)!r}) nicht bestimmen")


def _extract_sum_field0(val: Any, payload_attr: str) -> Any:
    raw = getattr(val, payload_attr)
    if isinstance(raw, (tuple, list)):
        return raw[0] if raw else None
    return raw


def _arg_matches_type(val: Any, typ: TypeNode) -> bool:
    if isinstance(typ, PrimType):
        if typ.name == "i":
            return type(val) is int
        if typ.name == "f":
            return type(val) in (int, float)
        if typ.name == "b":
            return type(val) is bool
        if typ.name == "s":
            return type(val) is str
        return False
    if isinstance(typ, ListType):
        return isinstance(val, list) and all(_arg_matches_type(x, typ.elem) for x in val)
    return False


def _py_to_ir_arg(val: Any, typ: TypeNode) -> Any:
    if isinstance(typ, PrimType) and typ.name == "f":
        return float(val)
    if isinstance(typ, ListType):
        return tuple(_py_to_ir_arg(x, typ.elem) for x in val)
    return val


def _compare_values(ir_val: Any, py_val: Any, typ: TypeNode, payload_attr: str) -> tuple[bool, str]:
    if isinstance(typ, ResType):
        if not (isinstance(py_val, (tuple, list)) and len(py_val) == 2 and py_val[0] in ("ok", "err")):
            return False, f"Python gab kein ('ok'|'err', val) zurück: {py_val!r}"
        ir_tag = getattr(ir_val, "tag", None)
        if py_val[0] == "err":
            return (ir_tag == 1), f"Erwartet err (tag=1), erhalten tag={ir_tag} ({ir_val!r})"
        if ir_tag != 0:
            return False, f"Erwartet ok (tag=0), erhalten err ({ir_val!r})"
        return _compare_values(_extract_sum_field0(ir_val, payload_attr), py_val[1], typ.ok, payload_attr)

    if isinstance(typ, OptType):
        ir_tag = getattr(ir_val, "tag", None)
        if py_val is None:
            return (ir_tag == 0), f"Erwartet none (tag=0), erhalten {ir_val!r}"
        if ir_tag != 1:
            return False, f"Erwartet some({py_val!r}), erhalten none"
        return _compare_values(_extract_sum_field0(ir_val, payload_attr), py_val, typ.inner, payload_attr)

    if isinstance(typ, ListType):
        if not isinstance(py_val, (list, tuple)) or not isinstance(ir_val, (list, tuple)):
            return False, f"Listen-Mismatch: ir={ir_val!r} vs py={py_val!r}"
        if len(ir_val) != len(py_val):
            return False, f"Listenlänge {len(ir_val)} != {len(py_val)}"
        for idx, (iv, pv) in enumerate(zip(ir_val, py_val)):
            ok_el, msg = _compare_values(iv, pv, typ.elem, payload_attr)
            if not ok_el:
                return False, f"Index {idx}: {msg}"
        return True, ""

    if isinstance(typ, PrimType):
        if typ.name == "f":
            if isinstance(ir_val, (int, float)) and isinstance(py_val, (int, float)):
                if math.isclose(float(ir_val), float(py_val), rel_tol=1e-6, abs_tol=1e-6):
                    return True, ""
            return False, f"Float {ir_val!r} != {py_val!r}"
        if typ.name == "b":
            return (type(ir_val) is bool and type(py_val) is bool and ir_val == py_val), f"{ir_val!r} != {py_val!r}"
        return (ir_val == py_val), f"{ir_val!r} != {py_val!r}"

    return False, f"Nicht unterstützter Rückgabetyp für Auto-Gate: {typ!r}"


# --- Gemini REST Call ---

def call_gemini_json(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    *,
    temperature: float = 0.85,
    max_tokens: int = 32768,
    thinking_level: str = "MEDIUM",
    timeout: int = 240,
) -> dict[str, Any]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    gen_cfg: dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max_tokens,
        "responseMimeType": "application/json",
    }
    if thinking_level:
        gen_cfg["thinkingConfig"] = {"thinkingLevel": thinking_level}

    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": gen_cfg,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode("utf-8"))

    cand = raw["candidates"][0]
    finish = cand.get("finishReason")
    usage = raw.get("usageMetadata", {})
    parts = cand.get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()

    if text.startswith("```"):
        text = re.sub(r"^```[^\n]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text).strip()

    if not text:
        raise ValueError(
            f"Leere Antwort (finishReason={finish}, "
            f"thought={usage.get('thoughtsTokenCount')}, "
            f"cand={usage.get('candidatesTokenCount')})"
        )
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Ungültiges JSON ({exc}; finishReason={finish}, "
            f"thought={usage.get('thoughtsTokenCount')}, "
            f"cand={usage.get('candidatesTokenCount')}, head={text[:160]!r})"
        ) from exc


# --- Automatisches Gate: Parse -> Typecheck -> Format -> v0.2 Verify -> Python-Äquivalenz ---

def verify_candidate(item: dict[str, Any], payload_attr: str) -> tuple[bool, str, str]:
    py_code = str(item.get("py_code", "")).strip()
    v3_raw = str(item.get("v3_code", "")).strip()
    tests = item.get("tests") or []
    if not py_code or not v3_raw or len(tests) < 3:
        return False, "", "Unvollständige Felder oder zu wenige Tests"
    if _FORBIDDEN_PY_RE.search(py_code):
        return False, "", "Verbotener Import/Aufruf in Python-Referenz"

    # 1. Parse + Kanonisches Format + Idempotenz + v0.2-Backend-Verify
    try:
        prog_ast = parse_v3(v3_raw)
        canon = format_v3(v3_raw)
        if format_v3(canon) != canon:
            return False, "", "Formatter nicht idempotent"
        v2_code = compile_v3(canon, verify_backend=True)
    except (V3ParseError, V3CompileError, IRParseError, IRVerifyError) as exc:
        return False, "", f"v0.3-Compile-Fehler: {exc}"

    f0_nodes = [fn for fn in prog_ast.funcs if fn.name == "f0"]
    if not f0_nodes:
        return False, "", "Keine Funktion f0 definiert"
    f0_params = f0_nodes[0].params
    ret_type = f0_nodes[0].ret_type

    # 2. Python-Referenz laden
    ns: dict[str, Any] = {}
    try:
        exec(py_code, ns)
    except Exception as exc:
        return False, "", f"Python-Exec-Fehler: {exc}"
    solve_fn = ns.get("solve")
    if not callable(solve_fn):
        return False, "", "Python-Funktion solve() fehlt"

    # 3. Test-Äquivalenz auf allen Testfällen prüfen
    v2_prog = parse(v2_code)
    for idx, tc in enumerate(tests):
        args = tc.get("args")
        if not isinstance(args, list) or len(args) != len(f0_params):
            return False, "", f"Test {idx}: Argumentanzahl passt nicht ({len(args) if isinstance(args, list) else 'n/a'} != {len(f0_params)})"
        for p_idx, (arg, param) in enumerate(zip(args, f0_params)):
            if not _arg_matches_type(arg, param.typ):
                return False, "", f"Test {idx}: Arg {p_idx} ({type(arg).__name__}) passt nicht zu {param.typ}"
        try:
            py_res = solve_fn(*args)
        except Exception as exc:
            return False, "", f"Test {idx}: Python-Exception {exc}"

        handlers, _ = make_buffered_ext()
        try:
            interp = Interpreter(v2_prog, ext_handlers=handlers, verify=False, max_steps=100_000, max_depth=256)
            ir_args = tuple(_py_to_ir_arg(a, p.typ) for a, p in zip(args, f0_params))
            ir_res = interp.call("f0", *ir_args)
        except Exception as exc:
            return False, "", f"Test {idx}: IR-Runtime-Fehler ({type(exc).__name__}): {exc}"

        ok_cmp, reason = _compare_values(ir_res, py_res, ret_type, payload_attr)
        if not ok_cmp:
            return False, "", f"Test {idx} Mismatch: {reason}"

    return True, canon, ""


# --- Synthetische Repair-Beispiele (0 extra API-Calls, echte Compiler-Diagnostics) ---

def _mutate_for_repair(canon: str, rng: random.Random) -> tuple[str, str, str] | None:
    """Erzeugt eine realistische Kleinmodell-Fehlmutation + echtes Compiler-Feedback."""
    candidates: list[tuple[str, str]] = []

    # 1. Rust-Prior: 'let ' vor erster Zuweisung
    m = re.search(r"(?m)^([a-z][a-z0-9_]*\s*(?::[^=\n]+)?=\s*)", canon)
    if m:
        candidates.append(("parse", canon[: m.start()] + "let " + canon[m.start() :]))

    # 2. Rust-Prior: 'return ' statt 'ret '
    if "\nret " in canon:
        candidates.append(("parse", canon.replace("\nret ", "\nreturn ", 1)))

    # 3. Fehlendes Typ-Annotation bei leerer Liste/Map -> V301
    m_empty = re.search(r"(?m)^([a-z][a-z0-9_]*)\s*:\s*(?:\[[^\]]+\]|\{[^}]+\})\s*=\s*(\[\]|\{\})$", canon)
    if m_empty:
        candidates.append(("verify", canon[: m_empty.start()] + f"{m_empty.group(1)} = {m_empty.group(2)}" + canon[m_empty.end() :]))

    # 4. ok_or(x, ...)? -> x? -> V309
    m_okor = re.search(r"ok_or\(([^,]+),\s*\"[^\"]*\"\)\?", canon)
    if m_okor:
        candidates.append(("verify", canon[: m_okor.start()] + f"{m_okor.group(1)}?" + canon[m_okor.end() :]))

    # 5. Fehlende T/E-Deklaration -> V005
    if canon.startswith(("T ", "E ")):
        first_nl = canon.find("\n")
        if first_nl != -1:
            candidates.append(("verify", canon[first_nl + 1 :]))

    # 6. Fehlendes '?? fallback' -> V201 / V305 / V308
    m_coal = re.search(r"([a-z][a-z0-9_]*\[[^\]]+\])\s*\?\?\s*[^)\n]+", canon)
    if m_coal:
        candidates.append(("verify", canon[: m_coal.start()] + m_coal.group(1) + canon[m_coal.end() :]))

    # 7. Fehlendes letztes 'ret ...' -> V102
    ret_matches = list(re.finditer(r"(?m)^ret [^\n]+\n", canon))
    if ret_matches:
        last_ret = ret_matches[-1]
        candidates.append(("verify", canon[: last_ret.start()] + canon[last_ret.end() :]))

    rng.shuffle(candidates)
    for expected_stage, broken in candidates:
        try:
            compile_v3(broken, verify_backend=True)
        except V3ParseError as exc:
            return broken, "parse", str(exc)
        except V3CompileError as exc:
            fb = "\n".join(str(d) for d in exc.diagnostics[:10])
            return broken, "verify", fb
        except (IRParseError, IRVerifyError):
            continue
    return None


DOMAINS: list[str] = [
    "network packet routing", "warehouse inventory", "calendar & time slots",
    "DNA/bioinformatics sequences", "orderbook / trading ledger", "filesystem quotas",
    "music/MIDI event streams", "flight itineraries", "telemetry & IoT sensors",
    "build-system dependencies", "text diff & editing", "board-game move validation",
    "access-control policies", "compression & encoding", "firewall rule evaluation",
    "shipping container loading", "energy grid load balancing", "database query planning",
    "compiler symbol tables", "chat / notification throttling", "parking garage billing",
    "railway timetable conflicts", "image pixel runs", "cryptographic checksums",
]

_STOPWORDS = {"with", "and", "the", "for", "from", "into", "using", "via", "at", "in", "of", "to", "a"}


def _title_tokens(title: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", title.lower()) if len(w) > 2 and w not in _STOPWORDS}


def _is_near_duplicate(title: str, existing_token_sets: list[set[str]], threshold: float = 0.6) -> bool:
    toks = _title_tokens(title)
    if not toks:
        return False
    for prev in existing_token_sets:
        union = toks | prev
        if union and (len(toks & prev) / len(union)) >= threshold:
            return True
    return False


def _fetch(
    api_key: str,
    model: str,
    max_tokens: int,
    thinking_level: str,
    timeout: int,
    batch_id: int,
    cat: str,
    prompt: str,
) -> tuple[int, str, list[dict[str, Any]], str | None]:
    try:
        data = call_gemini_json(
            api_key, model, TEACHER_SYSTEM, prompt,
            max_tokens=max_tokens,
            thinking_level=thinking_level,
            timeout=timeout,
        )
        return batch_id, cat, data.get("tasks", []), None
    except Exception as exc:
        return batch_id, cat, [], str(exc)


def make_user_prompt(desc: str, sig: str) -> str:
    return f"Task: {desc.strip()}\nSignature: {sig.strip()}\nOutput ONLY the llm-ir-v0.3 program."


def main() -> None:
    ap = argparse.ArgumentParser(description="Generiert verifizierten llm-ir-v0.3 QLoRA-Datensatz")
    ap.add_argument("--model", default="gemini-4-hydrogen")
    ap.add_argument("--target", type=int, default=20, help="Anzahl verifizierter Aufgaben (z. B. 20 Smoke, 800 Voll)")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--thinking-level", default="MEDIUM")
    ap.add_argument("--workers", type=int, default=8, help="Parallele API-Requests")
    ap.add_argument("--timeout", type=int, default=900, help="HTTP-Timeout in Sekunden (Flex: >=600)")
    ap.add_argument("--repair-ratio", type=float, default=0.35, help="Anteil zusätzlicher Repair-Dialoge")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY (oder GOOGLE_API_KEY) ist nicht gesetzt.")

    payload_attr = _probe_sum_payload_attr()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.out_dir / "v3_verified_tasks.jsonl"
    sft_path = args.out_dir / "v3_train_sft.jsonl"
    py_path = args.out_dir / "py_control_sft.jsonl"

    seen_hashes: set[str] = set()
    seen_titles_by_cat: dict[str, list[str]] = {}
    seen_title_tokens: list[set[str]] = []
    accepted = 0
    if raw_path.exists():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            seen_hashes.add(rec["hash"])
            t = rec.get("title", "")
            seen_titles_by_cat.setdefault(rec.get("category", ""), []).append(t)
            seen_title_tokens.append(_title_tokens(t))
            accepted += 1
    print(f"Start: {accepted}/{args.target} bereits verifiziert (payload_attr='{payload_attr}')")

    rng = random.Random(args.seed + accepted)
    attempts = 0
    cat_idx = accepted % len(CATEGORIES)

    in_flight = set()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        try:
            while accepted < args.target:
                remaining = args.target - accepted
                max_parallel = min(args.workers, max(1, (remaining + args.batch_size - 1) // args.batch_size))

                while len(in_flight) < max_parallel:
                    cat_name, cat_desc = CATEGORIES[cat_idx % len(CATEGORIES)]
                    cat_idx += 1
                    attempts += 1
                    need = min(args.batch_size, remaining)
                    domain = rng.choice(DOMAINS)
                    prev_titles = seen_titles_by_cat.get(cat_name, [])[-40:]
                    avoid_block = (
                        "\nAlready generated in this category (DO NOT repeat or rephrase these ideas):\n- "
                        + "\n- ".join(prev_titles)
                        if prev_titles else ""
                    )
                    user_prompt = (
                        f"Generate {need} distinct, medium-to-hard programming tasks in category '{cat_name}' ({cat_desc}).\n"
                        f"Use the problem domain '{domain}' as inspiration (distinct algorithm, not a trivial wrapper).\n"
                        f"Vary return types (plain values, lists, opt<T>, res<T, s>) and data structures (structs T, enums E, maps).\n"
                        f"Double-check every v3_code strictly follows llm-ir-v0.3 syntax, scoping, immutability, and typing rules "
                        f"and matches py_code on all tests (including edge cases and integer truncation toward zero)."
                        f"{avoid_block}"
                    )
                    in_flight.add(pool.submit(_fetch, api_key, args.model, args.max_tokens, args.thinking_level, args.timeout, attempts, cat_name, user_prompt))

                done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                for fut in done:
                    b_id, cat_name, tasks, api_err = fut.result()
                    if api_err:
                        print(f"[Batch {b_id} | {cat_name}] API/JSON-Fehler: {api_err}")
                        continue

                    batch_ok = 0
                    for item in tasks:
                        if accepted >= args.target:
                            break
                        ok_v, canon, err = verify_candidate(item, payload_attr)
                        if not ok_v:
                            print(f"  REJECT ({item.get('title', '?')}): {err[:140]}")
                            continue
                        title = str(item.get("title", "")).strip()
                        if _is_near_duplicate(title, seen_title_tokens):
                            print(f"  SKIP_DUP ({title})")
                            continue
                        h = hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]
                        if h in seen_hashes:
                            continue
                        seen_hashes.add(h)

                        # --- ab hier unverändert: rec / sft_single / sft_repair / py_single schreiben ---
                        user_msg = make_user_prompt(item["description"], item["v3_signature"])
                        rec = {
                            "hash": h,
                            "category": cat_name,
                            "title": title,
                            "description": item["description"],
                            "v3_signature": item["v3_signature"],
                            "v3_code": canon,
                            "py_code": item["py_code"].strip(),
                            "tests": item["tests"],
                        }
                        with raw_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        with sft_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps({
                                "messages": [
                                    {"role": "system", "content": LIR3_TRAIN_SYSTEM_PROMPT},
                                    {"role": "user", "content": user_msg},
                                    {"role": "assistant", "content": canon},
                                ]
                            }, ensure_ascii=False) + "\n")
                        if rng.random() < args.repair_ratio:
                            mut = _mutate_for_repair(canon, rng)
                            if mut is not None:
                                broken, stage, fb = mut
                                with sft_path.open("a", encoding="utf-8") as f:
                                    f.write(json.dumps({
                                        "messages": [
                                            {"role": "system", "content": LIR3_TRAIN_SYSTEM_PROMPT},
                                            {"role": "user", "content": user_msg},
                                            {"role": "assistant", "content": broken},
                                            {"role": "user", "content": f"Your previous output failed ({stage}):\n{fb}\nFix it and output ONLY the corrected code."},
                                            {"role": "assistant", "content": canon},
                                        ]
                                    }, ensure_ascii=False) + "\n")
                        with py_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps({
                                "messages": [
                                    {"role": "system", "content": "Output ONLY valid Python 3 code implementing `solve`."},
                                    {"role": "user", "content": f"Task: {item['description'].strip()}\nOutput ONLY Python 3 code defining `solve`."},
                                    {"role": "assistant", "content": rec["py_code"]},
                                ]
                            }, ensure_ascii=False) + "\n")

                        seen_titles_by_cat.setdefault(cat_name, []).append(title)
                        seen_title_tokens.append(_title_tokens(title))
                        accepted += 1
                        batch_ok += 1
                        print(f"  ACCEPT [{accepted}/{args.target}] ({cat_name}) {title} ({len(canon)} chars)")

                    print(f"[Batch {b_id} | {cat_name}] {batch_ok}/{len(tasks)} akzeptiert")
        finally:
            for f in in_flight:
                f.cancel()


if __name__ == "__main__":
    main()