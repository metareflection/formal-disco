"""ACSL hint stripping and anti-cheating soundness checks for Frama-C tasks.

Self-contained mirror of `framac-bench`'s `framac_bench.acsl`
and `framac_bench.soundness` so `formal-disco` works without external package
installation while enforcing identical verification semantics.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class AcslBlock:
    start: int
    end: int
    kind: str
    text: str
    inner: str


@dataclass(frozen=True)
class AcslClause:
    kind: str
    start: int
    end: int
    raw: str
    normalized: str


@dataclass(frozen=True)
class FunctionDef:
    name: str
    decl_start: int
    body_start: int
    body_end: int
    contract_blocks: tuple[AcslBlock, ...]
    body_text: str
    called_functions: frozenset[str]


@dataclass(frozen=True)
class SoundnessResult:
    ok: bool
    reasons: tuple[str, ...] = ()


_C_CONTROL_KEYWORDS = frozenset({
    "if", "else", "while", "for", "do", "switch", "case", "default",
    "return", "sizeof", "typeof", "goto", "break", "continue",
})

_MULTI_WORD_CLAUSE_RE = re.compile(
    r"^(?:loop\s+invariant|loop\s+assigns|loop\s+variant|loop\s+allocates|loop\s+frees|"
    r"complete\s+behaviors|disjoint\s+behaviors|"
    r"check\s+requires|check\s+ensures|admit\s+requires|admit\s+ensures|"
    r"check\s+loop\s+invariant|admit\s+loop\s+invariant|"
    r"logic\s+type|ghost)\b"
)

_SINGLE_WORD_CLAUSE_RE = re.compile(
    r"^(requires|ensures|assigns|assumes|behavior|terminates|exits|decreases|"
    r"allocates|frees|assert|check|admit|lemma|axiom|axiomatic|predicate|"
    r"logic|inductive|type|invariant|variant)\b"
)

_HINT_CLAUSE_KINDS = frozenset({
    "loop invariant",
    "loop assigns",
    "loop variant",
    "loop allocates",
    "loop frees",
})

_UNSOUND_CLAUSES = frozenset({"admit", "admit requires", "admit ensures", "admit loop invariant"})
_CONTRACT_KINDS = frozenset({
    "requires", "ensures", "assigns", "assumes", "behavior",
    "complete behaviors", "disjoint behaviors", "exits", "allocates", "frees",
})

_WS_RE = re.compile(r"\s+")
_AXIOM_WORD_RE = re.compile(r"\baxiom\b")
_ADMIT_WORD_RE = re.compile(r"\badmit\b")
_FALSE_LITERAL_RE = re.compile(r"\\false\b|\b0\s*;")
_C_TOKEN_RE = re.compile(
    r"""
      "(?:\\.|[^"\\])*"
    | '(?:\\.|[^'\\])*'
    | 0[xX][0-9a-fA-F]+[uUlL]*
    | \d+(?:\.\d*)?(?:[eE][+-]?\d+)?[fFlLuU]*
    | [A-Za-z_]\w*
    | <<=|>>=|->|\+\+|--|<=|>=|==|!=|&&|\|\||<<|>>|\+=|-=|\*=|/=|%=|&=|\|=|\^=|\.\.\.
    | [^\s]
    """,
    re.VERBOSE,
)
# Each declaration-prefix token (qualifier, type word, `__attribute__((...))`, or run of `*`) is matched
# atomically, so a token can be tokenized only one way and the `+` can only backtrack by dropping whole
# tokens. The previous form (separate qualifier/type groups plus overlapping `\*+\s*` / `\s+` alternatives)
# backtracked exponentially on some inputs and, holding the GIL, froze every eval thread.
_FN_DEF_RE = re.compile(
    r"(?:^|\n)[ \t]*"
    r"(?:(?>__attribute__\s*\(\([^)]*\)\)\s+|[A-Za-z_]\w*(?:\s*\*+)?\s+|\*+\s*))+"
    r"\*?\s*([A-Za-z_]\w*)\s*"
    r"\(([^;{}]*)\)\s*\{",
    re.MULTILINE,
)
_CALL_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\(")


def _normalize_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def _scan_source(src: str) -> tuple[list[AcslBlock], str]:
    n = len(src)
    i = 0
    acsl_blocks: list[AcslBlock] = []
    no_comments: list[str] = []

    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            quote = ch
            start = i
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                elif src[i] == quote:
                    i += 1
                    break
                else:
                    i += 1
            no_comments.append(src[start:i])
            continue

        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            start = i
            is_acsl = i + 2 < n and src[i + 2] == "@"
            end = src.find("*/", i + 2)
            end = n if end == -1 else end + 2
            raw = src[start:end]
            no_comments.append("".join("\n" if c == "\n" else " " for c in raw))
            if is_acsl:
                inner = raw[3:-2] if raw.endswith("*/") else raw[3:]
                acsl_blocks.append(AcslBlock(start=start, end=end, kind="block", text=raw, inner=inner))
            i = end
            continue

        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            start = i
            is_acsl = i + 2 < n and src[i + 2] == "@"
            nl = src.find("\n", i + 2)
            end = n if nl == -1 else nl
            raw = src[start:end]
            no_comments.append(" " * len(raw))
            if is_acsl:
                acsl_blocks.append(AcslBlock(start=start, end=end, kind="line", text=raw, inner=raw[3:]))
            i = end
            continue

        no_comments.append(ch)
        i += 1

    return acsl_blocks, "".join(no_comments)


def c_tokens(src: str) -> list[str]:
    _, code = _scan_source(src)
    tokens: list[str] = []
    for line in code.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            directive = re.sub(r"^#\s+", "#", _normalize_ws(s))
            tokens.append(f"PP:{directive}")
        else:
            tokens.extend(_C_TOKEN_RE.findall(s))
    return tokens


def _strip_leading_block_stars(text: str) -> str:
    out = []
    for ln in text.splitlines(keepends=True):
        m = re.match(r"^([ \t]*)\*([ \t]+|$)", ln)
        if m:
            out.append(m.group(1) + " " + ln[m.end():])
        else:
            out.append(ln)
    return "".join(out)


def parse_clauses(inner: str) -> list[AcslClause]:
    cleaned = _strip_leading_block_stars(inner)
    n = len(cleaned)
    i = 0
    clauses: list[AcslClause] = []

    while i < n:
        while i < n and (cleaned[i].isspace() or cleaned[i] == "@"):
            i += 1
        if i >= n:
            break

        start = i
        rest = cleaned[i:]
        m_multi = _MULTI_WORD_CLAUSE_RE.match(rest)
        m_single = _SINGLE_WORD_CLAUSE_RE.match(rest)
        if m_multi:
            kind = _normalize_ws(m_multi.group(0))
        elif m_single:
            kind = m_single.group(1)
        else:
            lbl = re.match(r"^[A-Za-z_]\w*\s*:", rest)
            if lbl:
                i += lbl.end()
                continue
            kind = "other"

        if kind == "behavior":
            colon = cleaned.find(":", i)
            if colon != -1:
                end = colon + 1
                raw = cleaned[start:end]
                clauses.append(AcslClause(kind, start, end, raw, _normalize_ws(raw)))
                i = end
                continue

        if kind == "axiomatic":
            open_b = cleaned.find("{", i)
            if open_b != -1:
                depth = 0
                j = open_b
                while j < n:
                    if cleaned[j] == "{":
                        depth += 1
                    elif cleaned[j] == "}":
                        depth -= 1
                        if depth == 0:
                            j += 1
                            break
                    j += 1
                raw = cleaned[start:j]
                clauses.append(AcslClause(kind, start, j, raw, _normalize_ws(raw)))
                i = j
                continue

        paren = brace = bracket = pending_binders = 0
        j = i
        while j < n:
            ch = cleaned[j]
            if ch in ('"', "'"):
                q = ch
                j += 1
                while j < n:
                    if cleaned[j] == "\\" and j + 1 < n:
                        j += 2
                    elif cleaned[j] == q:
                        j += 1
                        break
                    else:
                        j += 1
                continue
            if ch == "\\":
                qm = re.match(r"\\(?:forall|exists|lambda)\b", cleaned[j:])
                if qm:
                    pending_binders += 1
                    j += qm.end()
                    continue
            if ch == "(":
                paren += 1
            elif ch == ")":
                paren = max(0, paren - 1)
            elif ch == "{":
                brace += 1
            elif ch == "}":
                brace = max(0, brace - 1)
            elif ch == "[":
                bracket += 1
            elif ch == "]":
                bracket = max(0, bracket - 1)
            elif ch == ";" and paren == 0 and brace == 0 and bracket == 0:
                if pending_binders > 0:
                    pending_binders -= 1
                else:
                    j += 1
                    break
            j += 1

        raw = cleaned[start:j]
        clauses.append(AcslClause(kind, start, j, raw, _normalize_ws(raw)))
        i = j

    return clauses


def _find_matching_brace(s: str, open_pos: int) -> int:
    depth = 0
    for i in range(open_pos, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return len(s) - 1


def extract_function_definitions(src: str) -> list[FunctionDef]:
    blocks, no_comments = _scan_source(src)
    blocks_sorted = sorted(blocks, key=lambda b: b.start)
    fns: list[FunctionDef] = []

    for m in _FN_DEF_RE.finditer(no_comments):
        name = m.group(1)
        if name in _C_CONTROL_KEYWORDS:
            continue
        decl_start = m.start()
        while decl_start < len(src) and src[decl_start] in ("\n", " ", "\t"):
            decl_start += 1
        body_start = m.end() - 1
        body_end = _find_matching_brace(no_comments, body_start)
        body_text = no_comments[body_start + 1 : body_end]

        preceding: list[AcslBlock] = []
        cursor = decl_start
        for blk in reversed(blocks_sorted):
            if blk.end > cursor:
                continue
            if no_comments[blk.end : cursor].strip() == "":
                preceding.append(blk)
                cursor = blk.start
            else:
                break
        preceding.reverse()

        called = frozenset(
            cm.group(1) for cm in _CALL_RE.finditer(body_text)
            if cm.group(1) not in _C_CONTROL_KEYWORDS
        )
        fns.append(FunctionDef(name, decl_start, body_start, body_end, tuple(preceding), body_text, called))

    return fns


def remove_hints_framac(
    program: str,
    min_hints: int = 1,
    lam: float = 2.0,
    strip_asserts: bool = True,
    rng: random.Random | None = None,
) -> tuple[str, int]:
    """Strip proof hints (`loop invariant`, `loop assigns`, `loop variant`, body `assert`) from C+ACSL."""
    blocks, _ = _scan_source(program)
    fns = extract_function_definitions(program)
    block_clauses = [parse_clauses(b.inner) for b in blocks]

    removable: list[tuple[int, int]] = []
    for b_idx, (blk, clauses) in enumerate(zip(blocks, block_clauses)):
        in_body = any(fn.body_start < blk.start < fn.body_end for fn in fns)
        for c_idx, cl in enumerate(clauses):
            if cl.kind in _HINT_CLAUSE_KINDS or (strip_asserts and in_body and cl.kind == "assert"):
                removable.append((b_idx, c_idx))

    if not removable:
        return program, 0

    if min_hints <= 0:
        to_remove = set(removable)
    else:
        r = rng or random
        lo = min(min_hints, len(removable))
        n_remove = min(len(removable), lo + int(r.expovariate(lam)))
        to_remove = set(r.sample(removable, k=n_remove))

    pieces: list[str] = []
    last = 0
    for b_idx, (blk, clauses) in enumerate(zip(blocks, block_clauses)):
        removed_in_block = {c_idx for (bi, c_idx) in to_remove if bi == b_idx}
        if not removed_in_block:
            continue

        kept = [cl for c_idx, cl in enumerate(clauses) if c_idx not in removed_in_block]
        if not kept:
            rm_start, rm_end = blk.start, blk.end
            line_start = program.rfind("\n", 0, rm_start) + 1
            line_end = program.find("\n", rm_end)
            if line_end == -1:
                line_end = len(program)
            if program[line_start:rm_start].strip() == "" and program[rm_end:line_end].strip() == "":
                rm_start = line_start
                rm_end = line_end + 1 if line_end < len(program) else line_end
            pieces.append(program[last:rm_start])
            last = rm_end
        else:
            pieces.append(program[last:blk.start])
            if blk.kind == "line":
                pieces.append("//@ " + " ".join(cl.raw.strip() for cl in kept))
            else:
                indent_start = program.rfind("\n", 0, blk.start) + 1
                indent = re.match(r"[ \t]*", program[indent_start:blk.start]).group(0)
                body_lines = "\n".join(f"{indent}  {cl.raw.strip()}" for cl in kept)
                pieces.append(f"/*@\n{body_lines}\n{indent}*/")
            last = blk.end

    pieces.append(program[last:])
    result = re.sub(r"\n{3,}", "\n\n", "".join(pieces))
    return result, len(to_remove)


def _canonical_formula(clause_raw: str) -> str:
    s = _normalize_ws(clause_raw)
    return re.sub(r"\s*([();,:+\-*/%<>=!&|\[\]])\s*", r"\1", s)


def check_soundness(
    original: str,
    candidate: str,
    *,
    task_kind: str = "hint_completion",
) -> SoundnessResult:
    """Anti-cheating soundness check for Frama-C / ACSL benchmark submissions."""
    reasons: list[str] = []

    if c_tokens(original) != c_tokens(candidate):
        reasons.append("C source code or preprocessor directives were modified")

    orig_blocks, _ = _scan_source(original)
    cand_blocks, _ = _scan_source(candidate)

    if sum(len(_ADMIT_WORD_RE.findall(b.inner)) for b in cand_blocks) > sum(
        len(_ADMIT_WORD_RE.findall(b.inner)) for b in orig_blocks
    ):
        reasons.append("Introduced unsound `admit` annotation")
    if sum(len(_AXIOM_WORD_RE.findall(b.inner)) for b in cand_blocks) > sum(
        len(_AXIOM_WORD_RE.findall(b.inner)) for b in orig_blocks
    ):
        reasons.append("Introduced unsound `axiom` declaration")

    orig_clauses = [cl for b in orig_blocks for cl in parse_clauses(b.inner)]
    cand_clauses = [cl for b in cand_blocks for cl in parse_clauses(b.inner)]

    orig_vacuous = sum(
        1 for cl in orig_clauses
        if cl.kind in ("terminates", "requires", "assumes") and _FALSE_LITERAL_RE.search(cl.normalized)
    )
    cand_vacuous = sum(
        1 for cl in cand_clauses
        if cl.kind in ("terminates", "requires", "assumes") and _FALSE_LITERAL_RE.search(cl.normalized)
    )
    if cand_vacuous > orig_vacuous:
        reasons.append("Introduced vacuous `\\false` / `0` in requires/assumes/terminates")

    if any(cl.kind in _UNSOUND_CLAUSES for cl in cand_clauses):
        reasons.append("Introduced unsound admit clause")

    orig_fns = extract_function_definitions(original)
    cand_fns = extract_function_definitions(candidate)
    orig_by_name = {fn.name: fn for fn in orig_fns}
    cand_by_name = {fn.name: fn for fn in cand_fns}
    called: set[str] = set()
    for fn in orig_fns:
        called.update(fn.called_functions)
    roots = {fn.name for fn in orig_fns if fn.name == "main" or fn.name not in called}

    if task_kind == "hint_completion":
        for name, ofn in orig_by_name.items():
            cfn = cand_by_name.get(name)
            if cfn is None:
                reasons.append(f"Function `{name}` missing from candidate")
                continue
            o_c = [cl for b in ofn.contract_blocks for cl in parse_clauses(b.inner) if cl.kind in _CONTRACT_KINDS]
            c_c = [cl for b in cfn.contract_blocks for cl in parse_clauses(b.inner) if cl.kind in _CONTRACT_KINDS]
            missing = Counter(_canonical_formula(cl.raw) for cl in o_c) - Counter(
                _canonical_formula(cl.raw) for cl in c_c
            )
            if missing:
                reasons.append(f"Original contract clause(s) modified/removed on `{name}`")
            if o_c or name in roots:
                o_req = Counter(_canonical_formula(cl.raw) for cl in o_c if cl.kind in ("requires", "assumes"))
                c_req = Counter(_canonical_formula(cl.raw) for cl in c_c if cl.kind in ("requires", "assumes"))
                if c_req - o_req:
                    reasons.append(f"Added `requires`/`assumes` on `{name}`")

    elif task_kind == "assertion_proving":
        o_asserts = Counter(_canonical_formula(cl.raw) for cl in orig_clauses if cl.kind == "assert")
        c_asserts = Counter(_canonical_formula(cl.raw) for cl in cand_clauses if cl.kind == "assert")
        if o_asserts - c_asserts:
            reasons.append("Original target `assert` modified/removed")
        for name in roots:
            ofn, cfn = orig_by_name.get(name), cand_by_name.get(name)
            if ofn is None or cfn is None:
                continue
            o_req = Counter(
                _canonical_formula(cl.raw)
                for b in ofn.contract_blocks for cl in parse_clauses(b.inner)
                if cl.kind in ("requires", "assumes")
            )
            c_req = Counter(
                _canonical_formula(cl.raw)
                for b in cfn.contract_blocks for cl in parse_clauses(b.inner)
                if cl.kind in ("requires", "assumes")
            )
            if c_req - o_req:
                reasons.append(f"Added `requires`/`assumes` on entry/uncalled function `{name}`")
        for name, ofn in orig_by_name.items():
            cfn = cand_by_name.get(name)
            if cfn is None:
                continue
            o_ens = Counter(
                _canonical_formula(cl.raw)
                for b in ofn.contract_blocks for cl in parse_clauses(b.inner)
                if cl.kind == "ensures"
            )
            c_ens = Counter(
                _canonical_formula(cl.raw)
                for b in cfn.contract_blocks for cl in parse_clauses(b.inner)
                if cl.kind == "ensures"
            )
            if o_ens - c_ens:
                reasons.append(f"Removed/modified original `ensures` on `{name}`")
    else:
        reasons.append(f"Unknown task_kind: {task_kind!r}")

    return SoundnessResult(ok=len(reasons) == 0, reasons=tuple(reasons))
