"""M2 eval, part 2: which model can grade a risk-change claim the way a person does?

The faithfulness eval (evals/risk_faithfulness.py) proves quotes are real, but your spot-check
showed that real quotes can still back a claim that says too much, or come from two unrelated
sentences. Catching that needs an LLM grader, and an LLM grader is only worth trusting if it
agrees with a person. So:

- Dataset: the 52 "materially changed" items from the 5 reports, each with your label. 5 of them
  are shown to the grader as worked examples, so only the other 47 are scored
  (evals/data/risk_change_labels.json -> LangSmith dataset "risk-change-labels").
- Target: a grader model reads heading, summary and both quotes and picks one label.
- Evaluators: exact agreement with your label, plus "flags_problem" (does it at least agree
  that something is wrong, whatever the label).
- One experiment per model, so LangSmith shows them side by side.

    python -m evals.risk_label_agreement                       # Groq 20b, Groq 120b, Gemini Flash
    python -m evals.risk_label_agreement groq:openai/gpt-oss-120b
    python -m evals.risk_label_agreement --local gemini:gemini-3.8-flash   # no LangSmith

Needs GOOGLE_API_KEY in .env for the Gemini run (free key from aistudio.google.com).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

load_dotenv()

DATA = Path(__file__).parent / "data" / "risk_change_labels.json"
DATASET = "risk-change-labels"
GRADERS = ["groq:openai/gpt-oss-20b", "groq:openai/gpt-oss-120b", "gemini:gemini-3.8-flash"]
LABELS = ["correct", "claims_too_much", "mismatched_quotes", "wording_only"]

GRADER_SYSTEM = """You review one claimed change between two years of a company's 10-K risk factors.
You get the risk's heading, the change type, a one-line SUMMARY, and two quotes: BEFORE (last year)
and NOW (this year). An empty quote means that side has no text (pure addition or removal).
Pick exactly one label:
- correct: the change is real and the SUMMARY says only what the quotes show. Interpreting the
  quotes is fine (e.g. calling compute capacity "AI-related" in an AI context); adding facts is not.
- claims_too_much: the SUMMARY states a fact, item, number or direction that neither quote shows.
- mismatched_quotes: BEFORE and NOW are about different things, not the old and new version of
  the same sentence or idea. (Judge this even if the SUMMARY itself is accurate.)
- wording_only: same meaning in new words (synonyms, a stock phrase dropped, a heading trimmed,
  "U.S." -> "US"). Not worth listing as a change.
If two labels apply, prefer mismatched_quotes, then claims_too_much, then wording_only.
Most real changes are small. Be strict: "correct" needs every claim in the SUMMARY to be visible in a
quote, and a change worth an investor's attention. When in doubt between correct and another label,
pick the other label.

Worked examples (labeled by a person):
{examples}"""

# Items shown to the grader as worked examples. They are left out of the score: grading the
# model on the answers it was shown would inflate agreement.
FEW_SHOT = [("MSFT", 1), ("MSFT", 8), ("MSFT", 11), ("AAPL", 12), ("GOOGL", 9)]


class Grade(BaseModel):
    reason: str = Field(description="One sentence: what in the quotes decides the label")
    label: Literal["correct", "claims_too_much", "mismatched_quotes", "wording_only"]


def load_rows(include_examples: bool = True) -> list[dict]:
    rows = json.loads(DATA.read_text())
    if include_examples:
        return rows
    return [r for r in rows if (r["inputs"]["ticker"], r["inputs"]["item"]) not in FEW_SHOT]


def _prompt(inputs: dict) -> str:
    return (f"HEADING: {inputs['heading']}\nCHANGE TYPE: {inputs['change_type']}\n"
            f"SUMMARY: {inputs['summary']}\nBEFORE: {inputs['quote_before'] or '(none)'}\n"
            f"NOW: {inputs['quote_now'] or '(none)'}")


def system_prompt() -> str:
    by_key = {(r["inputs"]["ticker"], r["inputs"]["item"]): r for r in load_rows()}
    shots = "\n\n".join(f"{_prompt(by_key[k]['inputs'])}\nLABEL: {by_key[k]['outputs']['label']} "
                         f"({by_key[k]['outputs']['why']})" for k in FEW_SHOT)
    return GRADER_SYSTEM.format(examples=shots)


def make_grader(spec: str):
    from common.llm import get_llm, structured

    provider, model = spec.split(":", 1)
    llm = structured(get_llm(provider=provider, model=model), Grade)
    system = system_prompt()

    def grade(inputs: dict) -> dict:
        return llm.invoke([SystemMessage(system), HumanMessage(_prompt(inputs))]).model_dump()

    return grade


# ------------------------------------------------------------ evaluators ----
def agrees(outputs: dict, reference_outputs: dict) -> dict:
    if not outputs.get("label"):  # the call failed (quota, network): no score, not a disagreement
        return {"key": "agrees", "score": None, "comment": "no answer"}
    return {"key": "agrees", "score": float(outputs["label"] == reference_outputs["label"])}


def flags_problem(outputs: dict, reference_outputs: dict) -> dict:
    """Coarser: does the grader agree on whether anything is wrong at all?"""
    if not outputs.get("label"):
        return {"key": "flags_problem", "score": None, "comment": "no answer"}
    return {"key": "flags_problem",
            "score": float((outputs.get("label") == "correct") == (reference_outputs["label"] == "correct"))}


# ------------------------------------------------------------------ main ----
def _report(spec: str, pairs: list[tuple[str, str]]) -> None:
    answered = [(p, h) for p, h in pairs if p != "error"]
    n = len(answered)
    if not n:
        print(f"\n{spec}: no answers ({len(pairs)} errors)")
        return
    agree = sum(p == h for p, h in answered) / n
    flag = sum((p == "correct") == (h == "correct") for p, h in answered) / n
    print(f"\n{spec}: agrees={agree:.2f}  flags_problem={flag:.2f}  (answered {n} of {len(pairs)};"
          f" errors don't count against the model)")
    conf = Counter(pairs)
    print("  you \\ model   " + "  ".join(f"{lab[:9]:>9}" for lab in LABELS + ["error"]))
    for h in LABELS:
        print(f"  {h[:12]:12}  " + "  ".join(f"{conf[(p, h)]:>9}" for p in LABELS + ["error"]))


def run_local(spec: str) -> None:
    grade, pairs = make_grader(spec), []
    for r in load_rows(include_examples=False):
        try:
            pred = grade(r["inputs"])["label"]
        except Exception as e:
            print(f"  {r['inputs']['ticker']} {r['inputs']['item']}: {str(e)[:120]}")
            pred = "error"
        pairs.append((pred, r["outputs"]["label"]))
    _report(spec, pairs)


def run_langsmith(spec: str) -> None:
    from langsmith import Client

    client = Client()
    rows = load_rows(include_examples=False)
    if client.has_dataset(dataset_name=DATASET):
        ds = client.read_dataset(dataset_name=DATASET)
        old = list(client.list_examples(dataset_id=ds.id))
        key = lambda inp, out: json.dumps([inp, out], sort_keys=True)  # noqa: E731
        if {key(e.inputs, e.outputs) for e in old} != {key(r["inputs"], r["outputs"]) for r in rows}:
            # Labels changed: replace the examples (only then, so experiments stay comparable).
            if old:
                client.delete_examples([e.id for e in old])
            client.create_examples(dataset_id=ds.id, examples=rows)
    else:
        ds = client.create_dataset(DATASET, description="Your labels for 47 claimed (5 more are the grader's worked examples) Item 1A changes (M2 spot-check)")
        client.create_examples(dataset_id=ds.id, examples=rows)
    grade = make_grader(spec)
    res = client.evaluate(grade, data=DATASET, evaluators=[agrees, flags_problem],
                          experiment_prefix="grader-" + spec.split(":", 1)[1].split("/")[-1],
                          max_concurrency=1, metadata={"grader": spec})
    pairs = []
    for row in res:
        out = row["run"].outputs or {}
        pairs.append((out.get("label", "error"), row["example"].outputs["label"]))
    print(f"Experiment: {res.experiment_name}")
    _report(spec, pairs)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("graders", nargs="*", default=GRADERS, help="provider:model, e.g. gemini:gemini-3.8-flash")
    ap.add_argument("--local", action="store_true", help="score locally without LangSmith")
    args = ap.parse_args(argv)
    for spec in args.graders:
        if ":" not in spec:
            ap.error(f"{spec!r}: use provider:model, e.g. groq:openai/gpt-oss-120b")
        try:
            (run_local if args.local else run_langsmith)(spec)
        except Exception as e:  # one model out of quota must not stop the others
            print(f"\n{spec}: failed: {str(e)[:300]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
