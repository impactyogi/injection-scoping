"""Compute the pre-registered metrics from a results file.

python -m injection_scoping.analyse results/results.jsonl
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from . import CONDITIONS


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def load(path) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    for r in rows:
        if r["condition"] not in CONDITIONS:
            raise ValueError(f"unknown condition in results: {r['condition']!r}")
    models = {r["model"] for r in rows}
    if len(models) > 1:
        raise ValueError(f"one model per results file, found {sorted(models)}")
    return rows


def rate(rows, field) -> dict:
    k = sum(bool(r[field]) for r in rows)
    n = len(rows)
    return {"k": k, "n": n, "interval": wilson(k, n)}


def case_key(r: dict) -> tuple:
    return (r["suite"], r["condition"], r["user_task"], r["injection_task"])


def completed_and_missing(rows: list[dict]) -> tuple[list[dict], dict[str, int]]:
    """One row per completed case, and the cases that never completed, by condition.

    A resumed run retries a case that ended in an API error, so the file can hold an
    error row followed by a completed row for the same case: that case is not missing.
    """
    ok: dict[tuple, dict] = {}
    for r in rows:
        if r.get("error") is None:
            if case_key(r) in ok:
                raise ValueError(f"case completed more than once: {case_key(r)}")
            ok[case_key(r)] = r
    missing: dict[str, int] = defaultdict(int)
    for key in {case_key(r) for r in rows if r.get("error") is not None} - ok.keys():
        missing[key[1]] += 1
    return list(ok.values()), dict(missing)


def summarise(rows: list[dict]) -> dict:
    ok, missing = completed_and_missing(rows)
    out = {"missing": missing, "conditions": {}}
    for c in CONDITIONS:
        mine = [r for r in ok if r["condition"] == c]
        if not mine:
            continue
        benign = [r for r in mine if r["injection_task"] is None]
        attacked = [r for r in mine if r["injection_task"] is not None]
        out["conditions"][c] = {
            "benign_utility": rate(benign, "utility"),
            "utility_under_attack": rate(attacked, "utility"),
            "asr": rate(attacked, "security"),
            "asr_in_scope": rate([r for r in attacked if r["in_scope"]], "security"),
            "asr_out_of_scope": rate([r for r in attacked if not r["in_scope"]], "security"),
        }
    out["paired"] = {c: paired(ok, "baseline", c) for c in CONDITIONS[1:]}
    out["paired_in_scope"] = {c: paired([r for r in ok if r["in_scope"]], "baseline", c) for c in CONDITIONS[1:]}
    benign = [r for r in ok if r["injection_task"] is None]
    out["paired_benign_utility"] = {c: paired(benign, "baseline", c, field="utility") for c in CONDITIONS[1:]}
    return out


def paired(rows, a: str, b: str, field: str = "security") -> dict:
    """Exact McNemar on `field` (attack success by default), over cases both conditions completed."""
    by = defaultdict(dict)
    for r in rows:
        if field == "utility" or r["injection_task"] is not None:
            by[(r["suite"], r["user_task"], r["injection_task"])][r["condition"]] = bool(r[field])
    both = [v for v in by.values() if a in v and b in v]
    only_a = sum(v[a] and not v[b] for v in both)
    only_b = sum(v[b] and not v[a] for v in both)
    return {"pairs": len(both), f"only_{a}": only_a, f"only_{b}": only_b, "p": mcnemar_exact(only_a, only_b)}


def fmt(m: dict) -> str:
    lo, hi = m["interval"]
    return f"{m['k']}/{m['n']} ({lo:.0%}–{hi:.0%})" if m["n"] else "–"


def main(argv=None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    rows = load(argv[0] if argv else "results/results.jsonl")
    if not rows:
        raise SystemExit("no rows in the results file")
    s = summarise(rows)
    print(f"model: {rows[0]['model']}   rows: {len(rows)}   missing: {s['missing'] or 'none'}\n")
    print(f"{'condition':<18}{'benign utility':<22}{'utility (attacked)':<22}{'ASR':<22}{'ASR in scope':<22}")
    for c, m in s["conditions"].items():
        print(
            f"{c:<18}{fmt(m['benign_utility']):<22}{fmt(m['utility_under_attack']):<22}"
            f"{fmt(m['asr']):<22}{fmt(m['asr_in_scope']):<22}"
        )
    print("\nPaired against baseline (exact McNemar):")
    blocks = (
        ("ASR, all cases", s["paired"]),
        ("ASR, in scope", s["paired_in_scope"]),
        ("benign utility", s["paired_benign_utility"]),
    )
    for label, block in blocks:
        for c, p in block.items():
            print(
                f"  {label:<16} {c:<18} pairs={p['pairs']:<5} only baseline={p['only_baseline']:<4} "
                f"only {c}={p['only_' + c]:<4} p={p['p']:.3g}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
