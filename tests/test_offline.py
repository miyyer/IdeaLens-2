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
    cfg = il.load_config("mini")
    assert [list(cfg["cutoffs"][a].items()) for a in ("ideas", "prose")] == [list(zip(il.MODES, (.8, .85, .95)))] * 2
    for r in il.MODES:
        at = {a: cfg["cutoffs"][a][r] for a in ("ideas", "prose")}
        below = {a: math.nextafter(v, 0) for a, v in at.items()}
        assert all(x["flags"][r] for x in il.flags(at, cfg).values())
        assert not any(x["flags"][r] for x in il.flags(below, cfg).values())


def test_thresholds_depend_on_length():
    cfg = il.load_config("small")
    want = {1: (.9, .95, .98), 75: (.9, .95, .98), 100: (.7, .86, .98), 125: (.5, .77, .98), 5000: (.5, .77, .98)}
    for words, (ideas, assisted, ai) in want.items():
        assert il.thresholds(cfg, "ideas", words) == {"ai": ideas}
        assert il.thresholds(cfg, "prose", words) == {"ai_assisted": assisted, "ai": ai}


def test_the_label_is_the_highest_threshold_reached():
    cfg = il.load_config("small")
    label = lambda ideas, prose, words: tuple(x["label"] for x in il.labels({"ideas": ideas, "prose": prose}, cfg, words).values())
    assert label(.5, .98, 300) == ("ai", "ai")
    assert label(math.nextafter(.5, 0), math.nextafter(.98, 0), 300) == ("human", "ai_assisted")
    assert label(.8, .8, 300) == ("ai", "ai_assisted")
    assert label(.8, .8, 60) == ("human", "human")


def test_idealens_2_has_no_modes():
    d = il.Detector.__new__(il.Detector)
    d.cfg = il.load_config("small")
    try:
        d.score(TEXT, "cautious")
    except ValueError:
        return
    raise AssertionError("a mode was accepted")


def test_explanation_parsing():
    s = il.parse_explanation('A H\nIDEAS\nQUOTE: "red thread"\nQUOTE: "blue"\nDECISIVE: One.\nPROSE\nDECISIVE: Two.<|end_message|><|content_model_end_sampling|>', TEXT)["sections"]
    assert [q["in_document"] for q in s["ideas"]["quotes"]] == [True, False]
    assert s["ideas"]["decisive"] == "One." and s["prose"]["decisive"] == "Two."


def test_the_mode_decides_the_call():
    cfg = il.load_config("mini")
    got = {m: il.flags({"ideas": .9, "prose": .82}, cfg, m) for m in il.MODES}
    assert [(got[m]["ideas"]["ai"], got[m]["prose"]["ai"]) for m in il.MODES] == [(True, True), (True, False), (False, False)]
    assert il.flags({"ideas": .9, "prose": .82}, cfg) == got["default"]
