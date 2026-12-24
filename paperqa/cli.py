import argparse
import json
import shutil
import sys
import tempfile
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from . import PipelineError
from .answer import answer
from .extract import LOW_CONFIDENCE, check_language, extract
from .ollama import Ollama
from .questions import identify
from .store import Store

SAMPLE = Path(__file__).resolve().parent.parent / "sample"
MARK = {"answered": "", "review": "⚠ Check this answer", "not_found": "", "error": "✖ Failed"}


def run_paper(path, store, client, lang, k, log=print, force_ocr=False):
    pages = extract(path, lang, force_ocr)
    warnings = [f"Page {p.number}: low OCR confidence ({p.confidence:.0f}/100), check the question text"
                for p in pages if p.confidence is not None and p.confidence < LOW_CONFIDENCE]
    text = "\n".join(p.text for p in pages)
    questions, more = identify(text, client)
    warnings += more
    if not questions:
        raise PipelineError("no questions found. Run the read command to see the text that was extracted")
    log(f"{len(questions)} question(s) found")
    for w in warnings:
        log(f"  warning: {w}")
    results = []
    for q in questions:
        t = time.time()
        r = answer(q, store, client, k)
        log(f"  {q.id:<12} {r['status']:<10} {time.time() - t:5.1f}s")
        results.append({**asdict(q), **r})
    return dict(paper=Path(path).name, model=client.model, warnings=warnings, questions=results)


def to_markdown(res):
    out = [f"# Answers: {res['paper']}", ""]
    out += [f"> Warning: {w}\n" for w in res["warnings"]]
    section = None
    for q in res["questions"]:
        if q["section"] and q["section"] != section:
            out += [f"## {q['section']}", ""]
        section = q["section"]
        if q["or_with_previous"]:
            out += ["**OR**", ""]
        marks = f" *({q['marks']} marks)*" if q["marks"] else ""
        stem = q["stem"] + " " if q["stem"] else ""
        out += [f"**{q['id']}. {stem}{q['text']}**{marks}", ""]
        out += [f"- {k}) {v}" for k, v in q["options"].items()] + ([""] if q["options"] else [])
        if MARK[q["status"]]:
            out += [f"{MARK[q['status']]}: {'; '.join(q['notes'])}", ""]
        if q["choice"] in q["options"]:
            out += [f"Answer: **{q['choice']}) {q['options'][q['choice']]}**", ""]
        if q["answer"]:
            out += [q["answer"], ""]
        if q["sources"]:
            out += ["Source: " + "; ".join(f"{s['doc']}, p. {s['page']}" for s in q["sources"]), ""]
    return "\n".join(out)


def selftest(args, client):
    """Run the bundled papers through the real model and compare with known answers."""
    expected = json.loads((SAMPLE / "expected.json").read_text("utf-8"))
    bad = 0
    with tempfile.TemporaryDirectory() as d:
        store = Store(Path(d) / "t.db", None if args.no_embed else client)
        if store.sync(SAMPLE / "docs"):
            raise PipelineError("sample documents could not be indexed")
        for paper in ("paper.pdf", "paper_scan.pdf", "paper_photo.jpg"):
            print(f"\n{paper}")
            got = {q["id"]: q for q in run_paper(SAMPLE / paper, store, client, "eng", args.top_k)["questions"]}
            if got.keys() != expected.keys():
                bad += 1
                print(f"  FAIL question list: {sorted(got)} instead of {sorted(expected)}")
            for qid, want in expected.items():
                q = got.get(qid)
                if not q:
                    continue
                said = (q["answer"] + " " + (q["choice"] or "")).lower()
                if want.get("not_found"):
                    ok = q["status"] == "not_found"
                elif "choice" in want:
                    ok = q["choice"] == want["choice"]
                else:
                    ok = q["status"] in ("answered", "review") and all(
                        any(w in said for w in alt.split("|")) for alt in want["contains"])
                if not ok:
                    bad += 1
                    print(f"  FAIL {qid}: expected {want}, got [{q['status']}] {said.strip()[:200]} {q['notes']}")
    print(f"\n{'SELF-TEST PASSED' if not bad else f'SELF-TEST: {bad} problem(s)'} ({client.model})")
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="paperqa", description="Answer question papers from your stored documents")
    ap.add_argument("--db", default="data/index.db")
    ap.add_argument("--model", default="qwen3.5:9b")
    ap.add_argument("--embed-model", default="qwen3-embedding:0.6b")
    ap.add_argument("--no-embed", action="store_true", help="keyword search only")
    ap.add_argument("--host", help="Ollama address (default http://127.0.0.1:11434)")
    ap.add_argument("--lang", default="eng", help="Tesseract languages, e.g. eng+mal")
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--top-k", type=int, default=5, help="passages given to the model per question")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="check that every tool and model is ready")
    sub.add_parser("selftest", help="run the bundled papers through the real model")
    p = sub.add_parser("index", help="index a folder of documents")
    p.add_argument("folder")
    for name, text in (("read", "show the extracted text and questions, without the model"),
                       ("answer", "answer a question paper")):
        p = sub.add_parser(name, help=text)
        p.add_argument("paper")
        p.add_argument("--force-ocr", action="store_true", help="ignore the PDF's own text layer")
    p.add_argument("--out", default="output")
    a = ap.parse_args(argv)
    client = Ollama(a.model, a.embed_model, a.host, a.num_ctx)
    try:
        check_language(a.lang)
        if a.cmd == "read":
            pages = extract(a.paper, a.lang, a.force_ocr)
            for pg in pages:
                print(f"--- page {pg.number} ({pg.method}{f', confidence {pg.confidence}' if pg.confidence else ''}) ---")
                print(pg.text)
            qs, warnings = identify("\n".join(pg.text for pg in pages))
            print("--- questions ---")
            for q in qs:
                print(f"[{q.id}] {q.stem + ' | ' if q.stem else ''}{q.text}  marks={q.marks} {q.options or ''}")
            print(*(f"warning: {w}" for w in warnings), sep="\n")
            return 0
        for tool in ("pdftotext", "pdftoppm", "pdfinfo"):
            if not shutil.which(tool):
                raise PipelineError(f"'{tool}' is not installed. On a Mac: brew install poppler")
        if not (a.cmd == "index" and a.no_embed):
            if missing := client.missing_models(not a.no_embed):
                raise PipelineError("models not downloaded. Run: " + " && ".join(f"ollama pull {m}" for m in missing))
        if a.cmd == "check":
            print("Ready: Tesseract, Poppler, Ollama and the models are all available")
            return 0
        if a.cmd == "selftest":
            return selftest(a, client)
        store = Store(a.db, None if a.no_embed else client)
        if a.cmd == "index":
            failed = store.sync(a.folder, a.lang)
            print(f"{store.count()} passages ready" + (f", {len(failed)} file(s) FAILED" if failed else ""))
            return 1 if failed or not store.count() else 0
        store.require_ready()
        res = run_paper(a.paper, store, client, a.lang, a.top_k, force_ocr=a.force_ocr)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        base = out / (Path(a.paper).stem + "_answers")
        base.with_suffix(".json").write_text(json.dumps(res, indent=2, ensure_ascii=False), "utf-8")
        base.with_suffix(".md").write_text(to_markdown(res), "utf-8")
        tally = Counter(q["status"] for q in res["questions"])
        print(", ".join(f"{v} {k}" for k, v in tally.items()), f"-> {base}.md and .json")
        return 1 if tally["error"] else 0
    except PipelineError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
