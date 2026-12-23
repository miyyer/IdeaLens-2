"""No network, no keys: python -m pytest tests"""
import hashlib, json, math, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import idealens as il

TEXT = "I marked the loose spoke with a bit of red thread and we walked to school."


def test_prompt_tokens_are_frozen():
    want = json.loads((Path(__file__).parent / "prompt_hashes.json").read_text())
    for name, h in want.items():
        ids = il.prompt_ids(il.load_config(name), TEXT)
        assert hashlib.sha256(json.dumps(ids).encode()).hexdigest() == h


def test_prose_averages_over_both_ideas_letters():
    log = lambda *p: [math.log(x) for x in p]
    s = il.combine(log(.2, .8), log(.1, .9), log(.95, .05))
    assert abs(s["ideas"] - .8) < 1e-12 and abs(s["prose"] - .22) < 1e-12


def test_flags_include_the_cutoff_itself():
    for name in ("mini", "small"):
        cfg = il.load_config(name)
        for r in il.RATES:
            at = {a: cfg["cutoffs"][a][r] for a in ("ideas", "prose")}
            below = {a: math.nextafter(v, 0) for a, v in at.items()}
            assert all(x["flags"][r] for x in il.flags(at, cfg).values())
            assert not any(x["flags"][r] for x in il.flags(below, cfg).values())


def test_explanation_parsing():
    s = il.parse_explanation('A H\nIDEAS\nQUOTE: "red thread"\nQUOTE: "blue"\nDECISIVE: One.\nPROSE\nDECISIVE: Two.<|end_message|><|content_model_end_sampling|>', TEXT)["sections"]
    assert [q["in_document"] for q in s["ideas"]["quotes"]] == [True, False]
    assert s["ideas"]["decisive"] == "One." and s["prose"]["decisive"] == "Two."
