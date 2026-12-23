# IdeaLens-Inkling

Scoring code for two detectors of AI-written text. Each answers two questions separately: did a human or an AI supply the **ideas**, and who wrote the **prose**? A human draft polished by a chatbot can come back as human ideas with AI prose.

| | [Mini](https://huggingface.co/mohitiyyer/idealens-inkling-2-mini) | [Small](https://huggingface.co/mohitiyyer/idealens-inkling-2-small) |
|---|---|---|
| Adapter size | 1.5 GB | 16.7 GB |
| Base model | Inkling 2 Mini, about 20 GB, one GPU | Inkling 2 Small, about 500 GB of GPU memory |
| Pre-ChatGPT writing flagged | 24 of 25,000 | 26 of 25,000 |
| AI articles caught in recent news | 149 of 188 | 168 of 188 |
| Evidence items that misstate the text | 9.0% | 2.8% |
| Start here if | you want your own hardware, or low cost | you want the best accuracy and explanations, on Tinker |

The two detection rows use the default cutoffs, and the news labels come from Pangram 4.1. The evidence row is from an audit of 120 documents, counting items that two AI judges both called false. The model pages have full results and limits.

## Install

```bash
git clone https://github.com/miyyer/idealens-inkling && cd idealens-inkling
pip install -r requirements.txt
```

## Score on Tinker (recommended for Small)

Set `TINKER_API_KEY` to your own key. The first command copies the adapter from Hugging Face into your Tinker account. You only need it once.

```bash
python idealens.py import --model mini        # or --model small
python idealens.py score article.txt --model mini
python idealens.py score article.txt --model mini --explain
```

Tinker bills you for storage (about 17 GB for Small) and, on paid models, for tokens. Mini uses Tinker's free model ID by default. Use `--base-model` to change it.

**Tested:** importing Mini this way gave the same scores as our original on all 24 texts we compared. We have not tried importing Small, though it uses the same steps.

## Score on your own GPU

**Not tested yet.** The cutoffs were set on Tinker, so score some texts you know the answer to before relying on them. Follow the [SGLang page for Inkling 2 Mini](https://docs.sglang.io/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini) to install a version that supports it, then:

```bash
hf download mohitiyyer/idealens-inkling-2-mini --local-dir adapter
python -m sglang.launch_server --model-path thinkingmachines/Inkling-2-Mini \
  --host 127.0.0.1 --port 30000 --tp-size 1 \
  --enable-lora --lora-paths idealens=./adapter --max-lora-rank 32 \
  --lora-backend triton --max-loras-per-batch 1
python idealens.py score article.txt --model mini --sglang http://127.0.0.1:30000
```

Small would need `--model-path thinkingmachines/Inkling-2-Small --tp-size 4` on four H200-class GPUs. We suggest Tinker instead. vLLM cannot load these adapters on the public compressed weights, because they also cover the expert layers.

## Reading the output

```json
{"ideas": {"p_ai": 0.02, "ai": false, "cutoff": 0.7197, "flags": {"0.05": false, "0.01": false, "0.001": false}},
 "prose": {"p_ai": 0.99, "ai": true,  "cutoff": 0.8287, "flags": {"0.05": true,  "0.01": true,  "0.001": true}}}
```

- `p_ai` is the probability the model gives to "AI". It is not calibrated, so compare it with the cutoff and do not read it as a chance.
- `flags` gives the call at each target false-positive rate on human text. `ai` is the one you chose with `--fpr` (default 0.01).
- Each model has its own prompt and cutoffs, in `models/`. They are not interchangeable.

A flag is evidence, not proof. Do not use it alone to accuse someone or to make decisions about grades, jobs or publication.

## Python

```python
import idealens as il
cfg = il.load_config("mini")
d = il.Detector(cfg, il.Tinker(cfg, "tinker://.../sampler_weights/idealens-mini"))
d.score(text); d.explain(text)
```

Offline tests: `pip install pytest && python -m pytest tests`

## Training data and papers

| Examples | Mini | Small |
|---|---:|---:|
| With a written explanation | 37,612 | 27,741 |
| Verdict only | 101,417 | 68,955 |
| **Total** | **139,029** | **96,696** |

The explanations come from our preprint, [Frontier models need only one text to unmask its human or AI author](https://arxiv.org/abs/2611.26216), where Claude Opus 5.5 and GPT-6.1 Sol wrote them. Judging ideas separately from prose, and most of the benchmark documents, come from [IdeaLens](https://arxiv.org/abs/2610.06778). The rest is [Anagram Training](https://huggingface.co/datasets/cal-data-audit/anagram-training). The model pages break this down by source.

Please cite both papers:

```bibtex
@misc{rajendhran2026idealensdetectingaiideas,
      title={IdeaLens: Detecting AI Ideas in Long-form Writing},
      author={Rishanth Rajendhran and Minjoon Choi and Jenna Russell and Ramya Namuduri and Deniz Bölöni-Turgut and Marzena Karpinska and John Wieting and Mohit Iyyer},
      year={2026},
      eprint={2610.06778},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2610.06778},
}

@misc{desai2026frontiermodelsneedtext,
      title={Frontier models need only one text to unmask its human or AI author},
      author={Atrey Desai and Deniz Bölöni-Turgut and Ty Brassington and Minjoon Choi and Jenna Russell and Rishanth Rajendhran and Bradley Emi and Hila Gonen and Hal Daumé III and John Wieting and Marzena Karpinska and Mohit Iyyer},
      year={2026},
      eprint={2611.26216},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2611.26216},
}
```

## Licences

- **Code:** [Apache 2.0](LICENSE).
- **Model adapters:** noncommercial use only, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
