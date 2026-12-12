"""Command line: oiwer-en {evaluate, score, normalize, prompt, add-model, rescore}.

    oiwer-en evaluate --csv data.csv --profile en-US --out scores.csv      (every model column: judge, lattice, scores)
    oiwer-en score --reference "So we're leaving at two thirty." --hypothesis "So we're leaving at 2:30"
    oiwer-en score --lattice lattice.json --hypothesis "So we're leaving at 2:30"
    oiwer-en add-model --csv data.csv --model "my-asr" --store shared.jsonl --profile en-US
    oiwer-en rescore --csv data.csv --store shared.jsonl --out scores.csv

The CSV has a `reference` column, one column per model, and optionally an id column (--id-column; default: the row
number). The shared lattice is stored as JSONL (shared.py); judge votes are cached next to it (<store>.votes.jsonl).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from . import __version__, corpus_cer, corpus_score, from_json, normalize, oicer, plain_wer, prompt_template, score
from .shared import SharedLattice, VoteCache, add_model, plan_model

PROFILES = ("en-US", "en-IN")


def _read_csv(path: str, id_column: str | None) -> tuple[list[dict], list[str]]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cols = list(rows[0]) if rows else []
    if "reference" not in cols:
        sys.exit(f"{path} has no 'reference' column")
    if id_column and id_column not in cols:
        sys.exit(f"{path} has no {id_column!r} column")
    for i, r in enumerate(rows):
        r["_id"] = str(r[id_column]) if id_column else str(i)
    return rows, cols


def _clips(rows: list[dict], model: str) -> list[tuple[str, str, str]]:
    return [(r["_id"], r["reference"] or "", r[model] or "") for r in rows]


def _table(shared: SharedLattice, rows: list[dict], cols: list[str], out_path: str | None = None) -> list[dict]:
    """print (and optionally write) OI-WER, OI-CER and plain WER of every model of the store that is a CSV column"""
    res = []
    for m in (m for m in shared.models if m in cols):
        lats = [shared.lattice(r["_id"], r["reference"] or "") for r in rows]
        s = corpus_score(score(r[m] or "", lat) for r, lat in zip(rows, lats, strict=True))
        c = corpus_cer(oicer(r[m] or "", lat) for r, lat in zip(rows, lats, strict=True))
        p = corpus_score(plain_wer(r[m] or "", r["reference"] or "") for r in rows)
        res.append(
            {
                "model": m,
                "errors": s.errors,
                "N": s.n,
                "ins": s.ins,
                "dels": s.dels,
                "subs": s.subs,
                "oiwer": round(s.oiwer, 3),
                "oicer": round(c.oicer, 3),
                "plain_wer": round(p.oiwer, 3),
            }
        )
    w = max([len(x["model"]) for x in res] + [5])
    print(f"{'model':<{w}}  {'OI-WER':>7}  {'errors':>7}  {'N':>7}  {'OI-CER':>7}  {'plain WER':>9}")
    for x in res:
        cells = f"{x['oiwer']:>7.3f}  {x['errors']:>7}  {x['N']:>7}  {x['oicer']:>7.3f}  {x['plain_wer']:>9.3f}"
        print(f"{x['model']:<{w}}  {cells}")
    if out_path and res:
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(res[0]))
            wr.writeheader()
            wr.writerows(res)
    return res


def _judge(shared: SharedLattice, x: argparse.Namespace):
    from .judge import GeminiJudge

    temperature = None if str(x.temperature).lower() == "none" else float(x.temperature)
    return GeminiJudge(
        profile=shared.profile,
        votes=x.votes,
        thinking=x.thinking,
        workers=x.workers,
        temperature=temperature,
        cache=not x.no_cache,
    )


def _open_store(store: Path, profile: str | None) -> SharedLattice:
    """the shared lattice at `store` (a new one if the file does not exist); --profile must match an existing store"""
    if not store.exists():
        return SharedLattice(profile or "en-US")
    shared = SharedLattice.load(store)
    if profile and profile != shared.profile:
        sys.exit(f"--profile {profile} differs from the store's ({shared.profile})")
    return shared


def _plan_row(shared: SharedLattice, model: str, clips, reuse: bool, votes: int) -> dict:
    cov, reused, todo = plan_model(shared, clips, reuse)
    return {
        "model": model,
        "regions": len(cov) + len(reused) + len(todo),
        "covered": len(cov),
        "reused": len(reused),
        "to_judge": len(todo),
        "requests": len(todo) * votes,
    }


def _report(rep) -> str:
    return (
        f"{rep.regions} regions, {rep.covered} already in the lattice, {rep.reused} already rejected (reused), "
        f"{rep.judged} judged ({rep.requests} requests), {rep.new_forms} new forms"
    )


def _add_judge_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--profile", choices=PROFILES, help="for a new store (default en-US)")
    p.add_argument("--id-column", help="column with the clip ids (default: the row number)")
    p.add_argument("--estimate", action="store_true", help="count regions and judge requests only; no API call")
    p.add_argument("--votes", type=int, default=1, help="judge calls per region (default 1)")
    p.add_argument("--temperature", default="0", help="judge temperature (default 0); 'none' = the model's default")
    p.add_argument("--thinking", default="low", help="judge thinking level (default low)")
    p.add_argument("--workers", type=int, default=16, help="parallel judge requests (default 16)")
    p.add_argument("--no-cache", action="store_true", help="send the whole prompt each time (no context cache)")
    p.add_argument(
        "--no-reuse",
        action="store_true",
        help="judge a region again even if the same words at the same place were already rejected for an earlier model",
    )
    p.add_argument("--out", help="write the scores table as CSV")


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="oiwer-en", description="English OI-WER with an LLM-judged shared lattice")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("score", help="OI-WER of one model text against a reference or a list lattice (no API call)")
    s.add_argument("--hypothesis", required=True)
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--reference", help="reference text (its base lattice: the reference words only)")
    g.add_argument("--lattice", help="JSON file: a list of slots, each a list of accepted strings")

    n = sub.add_parser("normalize", help="print the normalised tokens of a text")
    n.add_argument("text")

    p = sub.add_parser("prompt", help="print the judge prompt of a profile, with {placeholders}")
    p.add_argument("--profile", default="en-US", choices=PROFILES)

    e = sub.add_parser("evaluate", help="judge every model column in order, build the shared lattice, print the scores")
    e.add_argument("--csv", required=True)
    e.add_argument("--store", help="shared lattice JSONL (default: <csv>.lattice.jsonl; resumes if it exists)")
    e.add_argument(
        "--models",
        help="comma-separated model columns, in the order to add them "
        "(default: every column except reference and the id column, left to right)",
    )
    _add_judge_options(e)

    a = sub.add_parser("add-model", help="judge a model column and add its forms to the shared lattice, then rescore")
    a.add_argument("--csv", required=True)
    a.add_argument("--model", required=True, help="the model's column in the CSV")
    a.add_argument("--store", required=True, help="shared lattice JSONL (created if missing)")
    a.add_argument("--votes-cache", help="default: <store>.votes.jsonl")
    _add_judge_options(a)

    r = sub.add_parser("rescore", help="score every model of the store that is a column of the CSV (no API call)")
    r.add_argument("--csv", required=True)
    r.add_argument("--store", required=True)
    r.add_argument("--id-column")
    r.add_argument("--out")
    return ap


def _evaluate(x: argparse.Namespace) -> None:
    rows, cols = _read_csv(x.csv, x.id_column)
    if x.models:
        models = [m.strip() for m in x.models.split(",")]
    else:
        models = [c for c in cols if c not in ("reference", x.id_column)]
    missing = [m for m in models if m not in cols]
    if missing:
        sys.exit(f"not columns of {x.csv}: {missing}")
    store = Path(x.store or str(Path(x.csv).with_suffix("")) + ".lattice.jsonl")
    shared = _open_store(store, x.profile)
    todo = [m for m in models if m not in shared.models]
    if x.estimate:
        total = 0
        for m in todo:
            row = _plan_row(shared, m, _clips(rows, m), not x.no_reuse, x.votes)
            total += row["requests"]
            print(json.dumps(row))
        print(
            f"at most {total} judge requests for {len(todo)} models "
            "(fewer in practice: forms accepted for earlier models cover later ones)"
        )
        return
    if todo:
        judge = _judge(shared, x)
        cache = VoteCache(str(store) + ".votes.jsonl")
        for k, m in enumerate(todo, 1):
            try:
                rep = add_model(shared, m, _clips(rows, m), judge, cache, reuse_rejected=not x.no_reuse)
            except (RuntimeError, ValueError) as err:
                sys.exit(f"{m}: {err} (run again to resume: finished models and received votes are kept)")
            shared.save(store)
            print(f"[{k}/{len(todo)}] {m}: {_report(rep)}", flush=True)
    print(f"shared lattice: {store} (judge {shared.judge})")
    _table(shared, rows, cols, x.out)


def _add_model(x: argparse.Namespace) -> None:
    rows, cols = _read_csv(x.csv, x.id_column)
    if x.model not in cols:
        sys.exit(f"{x.model!r} is not a column of {x.csv}")
    store = Path(x.store)
    shared = _open_store(store, x.profile)
    if x.model in shared.models:
        sys.exit(f"{x.model!r} is already in {store}")
    clips = _clips(rows, x.model)
    if x.estimate:
        print(json.dumps(_plan_row(shared, x.model, clips, not x.no_reuse, x.votes)))
        return
    judge = _judge(shared, x)
    cache = VoteCache(x.votes_cache or str(store) + ".votes.jsonl")
    try:
        rep = add_model(shared, x.model, clips, judge, cache, reuse_rejected=not x.no_reuse)
    except (RuntimeError, ValueError) as err:
        sys.exit(str(err))
    shared.save(store)
    print(f"{x.model}: {_report(rep)}; judge {shared.judge}")
    _table(shared, rows, cols, x.out)


def main(argv: list[str] | None = None) -> None:
    x = _parser().parse_args(argv)
    if x.cmd == "normalize":
        print(json.dumps(normalize(x.text), ensure_ascii=False))
    elif x.cmd == "prompt":
        print(prompt_template(x.profile))
    elif x.cmd == "score":
        lat = from_json(Path(x.lattice).read_text(encoding="utf-8")) if x.lattice else x.reference
        sc = score(x.hypothesis, lat)
        out = {
            "errors": sc.errors,
            "N": sc.n,
            "ins": sc.ins,
            "dels": sc.dels,
            "subs": sc.subs,
            "oiwer": round(sc.oiwer, 3),
            "oicer": round(oicer(x.hypothesis, lat).oicer, 3),
        }
        if x.reference is not None:
            out["plain_wer"] = round(plain_wer(x.hypothesis, x.reference).oiwer, 3)
        print(json.dumps(out))
    elif x.cmd == "evaluate":
        _evaluate(x)
    elif x.cmd == "rescore":
        rows, cols = _read_csv(x.csv, x.id_column)
        _table(SharedLattice.load(x.store), rows, cols, x.out)
    elif x.cmd == "add-model":
        _add_model(x)


if __name__ == "__main__":
    main()
