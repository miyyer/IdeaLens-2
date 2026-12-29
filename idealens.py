"""Score a text with IdeaLens 2: did a human or an AI supply the ideas, and the prose?

  python idealens.py import --model mini                              # copy the adapter into your Tinker account
  python idealens.py score article.txt --model mini                   # score on Tinker
  python idealens.py score article.txt --model mini --sglang http://127.0.0.1:30000
  python idealens.py score article.txt --model mini --explain         # also write out the evidence
  python idealens.py score article.txt --model mini --mode cautious   # flag less

The model answers with two letters, ideas then prose (H human, A AI). We read the probabilities of those
letters instead of sampling them, and compare each probability with fixed thresholds. IdeaLens 2 labels ideas
human or AI, and prose human, AI-assisted or AI. IdeaLens 2 Mini flags each one as AI or not, in three modes.
"""
import argparse, json, math, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODES = ("catch_more", "default", "cautious")  # IdeaLens 2 Mini only, from the lowest cutoff to the highest
HEADER = [200001, 200004]  # opens the model's turn as plain text, so it answers without thinking first
MAX_REPLY = 5600


def load_config(name):
    return json.loads((HERE / "models" / f"{name}.json").read_text(encoding="utf-8"))


def letter_ids(cfg):
    t = cfg["letter_tokens"]
    return [[t[k]["H"], t[k]["A"]] for k in ("first", "second")]


def renderer(cfg):
    from tml_renderers.renderers import Inkling2
    return Inkling2(cfg["thinking_effort"])


def prompt_ids(cfg, text, r=None):
    """Token ids of the prompt the model was trained on."""
    from tml_renderers import chat
    if not text.strip():
        raise ValueError("The document is empty.")
    messages = [
        chat.Message(chat.Text(cfg["system"]), chat.Author(chat.AuthorKind.System)),
        chat.Message(chat.Text(cfg["user_template"].replace("{doc}", text)), chat.Author(chat.AuthorKind.User)),
    ]
    spans, _ = (r or renderer(cfg)).render_for_completion(messages)
    ids = [i for s in spans for i in s.span.tokens] + HEADER
    if len(ids) + MAX_REPLY >= cfg["max_tokens"]:
        raise ValueError("The document is too long for the model.")
    return ids


def share(logp):
    """P(A) from the log probabilities of H and A."""
    h, a = logp
    return 1 / (1 + math.exp(min(700.0, h - a)))


def combine(first, second_if_h, second_if_a):
    """Each argument is [log p(H), log p(A)]. The prose score averages over both possible ideas letters."""
    ideas = share(first)
    return {"ideas": ideas, "prose": (1 - ideas) * share(second_if_h) + ideas * share(second_if_a)}


def thresholds(cfg, axis, words):
    """The thresholds for a text of this length, from the lowest label to the highest. Short texts need higher scores."""
    short, long = cfg["threshold_words"]["short"], cfg["threshold_words"]["long"]
    w = min(1.0, max(0.0, (long - words) / (long - short)))
    return {label: round(w * t["short"] + (1 - w) * t["long"], 6) for label, t in cfg["thresholds"][axis].items()}


def labels(scores, cfg, words):
    """The label is the highest one whose threshold the score reaches."""
    out = {}
    for axis, p in scores.items():
        lines = thresholds(cfg, axis, words)
        out[axis] = {"p_ai": p, "label": ["human", *(k for k, t in lines.items() if p >= t)][-1], "thresholds": lines}
    return out


def flags(scores, cfg, mode="default"):
    out = {}
    for axis, p in scores.items():
        cuts = cfg["cutoffs"][axis]
        out[axis] = {"p_ai": p, "ai": p >= cuts[mode], "cutoff": cuts[mode], "flags": {m: p >= cuts[m] for m in MODES}}
    return out


def parse_explanation(reply, text):
    """Split a reply into its two sections and check that every quote really appears in the text."""
    reply = re.sub(r"(?:<\|\w+\|>\s*)+\Z", "", reply).strip()  # closing control tokens
    sections, parts = {}, re.split(r"(?m)^(IDEAS|PROSE)[ \t]*:?[ \t]*$", reply)
    for name, body in zip(parts[1::2], parts[2::2]):
        decisive = re.search(r"(?ms)^DECISIVE:[ \t]*(.*)\Z", body)
        quotes = re.findall(r'(?m)^QUOTE:[ \t]*"(.+)"[ \t]*$', body)
        sections[name.lower()] = {"decisive": decisive.group(1).strip() if decisive else "",
                                  "quotes": [{"text": q, "in_document": q in text} for q in quotes]}
    return {"text": reply, "sections": sections}


class Tinker:
    """Runs on Tinker, where the thresholds were set."""

    def __init__(self, cfg, path):
        import tinker
        self.t, self.cfg = tinker, cfg
        self.client = tinker.ServiceClient().create_sampling_client(model_path=path)

    def _branch(self, prompt, i):
        import torch
        letters = letter_ids(self.cfg)
        ids = prompt + [letters[0][i], letters[1][0]]
        targets = torch.full((len(ids) - 1, 2), -1, dtype=torch.int64)
        targets[-2:] = torch.tensor(letters)
        return self.client.sample(
            prompt=self.t.types.ModelInput.from_ints(ids), num_samples=1,
            sampling_params=self.t.types.SamplingParams(max_tokens=1, temperature=0),
            include_prompt_logprobs=True, prompt_logprobs_last_n=2,
            target_prompt_logprobs=self.t.types.TensorData.from_torch_sparse(targets, pad_value=-1))

    def letters(self, prompt):
        a, b = (f.result().target_prompt_logprobs.to_torch()[-2:].tolist() for f in [self._branch(prompt, i) for i in (0, 1)])
        first = [(x + y) / 2 for x, y in zip(a[0], b[0])]  # the same quantity, computed twice
        return first, a[1], b[1]

    def reply(self, prompt, stop):
        r = self.client.sample(prompt=self.t.types.ModelInput.from_ints(prompt), num_samples=1,
                               sampling_params=self.t.types.SamplingParams(max_tokens=MAX_REPLY, temperature=0, stop=stop))
        return list(r.result().sequences[0].tokens)


class SGLang:
    """Runs on your own SGLang server, started with the adapter loaded under the name `idealens`."""

    def __init__(self, cfg, url, lora="idealens"):
        self.cfg, self.url, self.lora = cfg, url.rstrip("/"), lora

    def _post(self, ids, params, **kw):
        import requests
        r = requests.post(self.url + "/generate", timeout=600,
                          json={"input_ids": ids, "lora_path": self.lora, "sampling_params": params, **kw})
        r.raise_for_status()
        return r.json()

    def _next(self, ids, wanted):
        meta = self._post(ids, {"temperature": 0, "max_new_tokens": 1}, return_logprob=True, token_ids_logprob=wanted)["meta_info"]
        got = {int(e[1]): float(e[0]) for e in meta["output_token_ids_logprobs"][0]}
        return [got[w] for w in wanted]

    def letters(self, prompt):
        first, second = letter_ids(self.cfg)
        jobs = [(prompt, first), (prompt + [first[0]], second), (prompt + [first[1]], second)]
        with ThreadPoolExecutor(3) as ex:
            return tuple(ex.map(lambda j: self._next(*j), jobs))

    def reply(self, prompt, stop):
        return list(self._post(prompt, {"temperature": 0, "max_new_tokens": MAX_REPLY, "stop_token_ids": stop})["output_ids"])


class Detector:
    def __init__(self, cfg, backend):
        self.cfg, self.backend, self.renderer = cfg, backend, renderer(cfg)

    def score(self, text, mode=None):
        if mode and "thresholds" in self.cfg:
            raise ValueError("IdeaLens 2 has no modes. They are only for IdeaLens 2 Mini.")
        scores = combine(*self.backend.letters(prompt_ids(self.cfg, text, self.renderer)))
        return labels(scores, self.cfg, len(text.split())) if "thresholds" in self.cfg else flags(scores, self.cfg, mode or "default")

    def explain(self, text):
        """The model picks its own letters here, so they can differ from the scores. Use the scores for decisions."""
        tokens = self.backend.reply(prompt_ids(self.cfg, text, self.renderer), list(self.renderer.stop()))
        return parse_explanation(self.renderer.tokenizer.decode(tokens), text)


def saved_path(name):
    return Path(f"idealens-{name}.tinker.json")


def import_adapter(cfg, folder=None, base_model=None, ttl=None):
    """Hugging Face adapter -> your Tinker account. Returns the path of a sampler you can score with."""
    import tinker
    from huggingface_hub import snapshot_download
    folder = Path(folder or snapshot_download(cfg["adapter"], allow_patterns=["adapter_*"]))
    rest, base = tinker.RestClient(), base_model or cfg["tinker_base_model"]
    lora = tinker.types.LoraConfig(rank=cfg["lora_rank"], train_attn=True, train_mlp=True, train_unembed=True)
    upload = rest.external_weights_upload_start(base_model=base, lora_config=lora).result()
    for name, target in upload.urls.items():
        print("uploading", name, file=sys.stderr)
        target.upload(folder / name)
    weights = rest.external_weights_upload_finish(upload.upload_id).result().tinker_path
    service = tinker.ServiceClient()
    status = "errored"
    try:
        client = service.create_training_client_from_state(weights)  # no training step is taken
        path = client.save_weights_for_sampler(f"idealens-{cfg['name']}", ttl_seconds=ttl).result().path
        status = "success"
    finally:
        service.close(status).result()
        rest.delete_checkpoint_from_tinker_path(weights).result()  # the upload copy; the sampler is what you keep
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    imp = sub.add_parser("import", help="copy the adapter from Hugging Face into your Tinker account")
    imp.add_argument("--folder", help="use an adapter already on disk")
    imp.add_argument("--base-model", help="Tinker model ID to load the adapter on")
    imp.add_argument("--ttl", type=int, help="delete the Tinker copy after this many seconds (default: keep it)")
    sc = sub.add_parser("score", help="score a UTF-8 text file ('-' reads standard input)")
    sc.add_argument("file")
    where = sc.add_mutually_exclusive_group()
    where.add_argument("--sglang", metavar="URL", help="score on your own SGLang server")
    where.add_argument("--tinker", metavar="PATH", help="sampler path on Tinker (default: the one saved by import)")
    sc.add_argument("--mode", choices=MODES, help="Mini only: how high a score must be to count as AI (see the README)")
    sc.add_argument("--explain", action="store_true", help="also generate the evidence behind the call")
    for p in (imp, sc):
        p.add_argument("--model", choices=("mini", "small"), default="mini")
    a = ap.parse_args()
    cfg = load_config(a.model)
    if a.command == "import":
        path = import_adapter(cfg, a.folder, a.base_model, a.ttl)
        saved_path(a.model).write_text(json.dumps({"sampler": path}, indent=1) + "\n")
        print(path)
        return
    if a.mode and "thresholds" in cfg:
        sys.exit("--mode is only for IdeaLens 2 Mini. IdeaLens 2 gives labels instead.")
    text = sys.stdin.read() if a.file == "-" else Path(a.file).read_text(encoding="utf-8")
    if a.sglang:
        backend = SGLang(cfg, a.sglang)
    else:
        if not a.tinker and not saved_path(a.model).exists():
            sys.exit(f"Run `python idealens.py import --model {a.model}` first, or pass --tinker or --sglang.")
        backend = Tinker(cfg, a.tinker or json.loads(saved_path(a.model).read_text())["sampler"])
    d = Detector(cfg, backend)
    out = d.score(text, a.mode)
    if a.explain:
        out["explanation"] = d.explain(text)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
