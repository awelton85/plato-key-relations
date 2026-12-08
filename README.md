# plato-key-relations

**Which facts survive being moved from one language model into another, and why do the rest fail?**

*Plato's Key* (Hazy Research, Nov 2026) showed that a single rotation plus one scale, fit in closed form, can carry "fact keys" between unrelated LLMs. A fact key is the hidden state at a subject's last token. Transplanting a key from model A into model B lets B answer about that subject. The paper reported overall transfer rates but no breakdown by kind of fact. This repo fills that in for one model pair, then follows the failures for seven phases.

- **Models:** Meta-Llama-3.1-8B (base) ↔ Qwen3-8B-Base, both Q8_0 GGUF, 4,096 dims, different labs and training data.
- **Facts:** the 26 factual relations from Hernandez et al. 2023, *Linearity of Relation Decoding* ([evandez/relations](https://github.com/evandez/relations), MIT): 9,568 facts with 3-shot prompts.
- **Run on:** one Windows workstation, llama.cpp Vulkan build, AMD RX 7800 XT.

## Main results

| Phase | Question | Answer |
|---|---|---|
| 1 | Does one rotation match subjects across models? | Yes: the rotated key's nearest neighbour is the same fact **91%** of the time in both directions (chance 0.06%), including for relations left out of the fit. Failures **cluster hard**: about 2/3 of misses fall in two relations (Arabic star names, obscure Antarctic landmarks) that make up 21% of the facts. These are crowded look-alike names, not a different kind of knowledge. |
| 2 | Can the recipient *use* a transplanted key? | Transfer 61% / 58% against a self-swap of 67% / 65%, so about **0.9 of self** (the paper reported 0.75). On facts only the donor knows: 27% / 30% recovered, with controls under 2%. Category answers (instrument, sport, continent, language) transfer almost fully. Specific-name answers (parents, CEOs) fail **even with the model's own key**. |
| 3 | Is a name failure a single-token problem? | Partly. Swapping into a blank "Xyz" carrier, so there is no competing name, lifts transfer to about 78% overall (self about 85%). Star names were held back by the competing name; parents by needing more layers. But for name answers, transfer stays far behind self even when self works (fathers about 13% vs 47–50%). |
| 4 | Is the rotation fitted on the wrong facts? | No. Fitting on people only made name transfer *worse* than the full fit (16% vs 21%). It beat a random fit of the same size (7%), but size mattered more: halving the fit set cut names from 21% to 7%. |
| 5 | Is the fit short of data? | Only partly. Names improve up to about 3,000 fit pairs and then flatten at 18–27% (self 51–58%). Categories stay flat at about 88%. |
| 6 | Would a more flexible map help? | Hardly. A ridge map brings keys about 30% closer but moves names only 2–4 points. |
| 7 | Multiple choice instead of free recall | **The main result.** The rotated key picks the right father or CEO out of 10 options **91–93%** of the time, though free recall was only 18–27%. For "dark" facts, the recipient's *own* key recognizes the right name 79–92% of the time, as well as or better than the donor key does. So no name knowledge crossed: the key carried *who*, and the recipient looked the name up in its own memory. Categories genuinely transfer (dark instruments: donor key 72% vs the recipient's own key 24%). |

**The picture that fits every phase:** category attributes are written *into* the subject key along directions both models share, so an approximate key still works. Specific names are stored elsewhere and looked up *by* the key, which needs a near-exact key to recall a name but only an approximate one to recognize it. That's the tip-of-the-tongue pattern, appearing in the models too.

Full design, predictions written before any data came in, scoring, and every result: [NOTES.md](NOTES.md). Per-phase tables: `results/`.

## Layout

| Path | What |
|---|---|
| `build_facts.py` | Builds `facts.tsv` (and `texts_extract.txt`) from the relations dataset |
| `known_check.py` | Greedy 3-shot completion: which facts each model knows (`known_*.tsv`) |
| `analyze.py` | Phase 1: Procrustes rotation + scale, matching, residuals, clustering stats |
| `run_all.ps1` | Phase 1 end to end (model hash check, llama-server, key extraction, analysis) |
| `phase2/key-swap.cpp` | The patching tool: overwrites the recipient's residual at one token and layer, then generates. It refuses to run unless the patch applies exactly once. Rebuilt in phases 3 and 7 with more modes |
| `phaseN/phaseN.py`, `run_phaseN.ps1` | Each phase's job builder, runner and scorer |
| `phaseN/*_out.tsv` | Raw per-fact outputs |
| `results/` | Per-phase result tables, both directions |

Not included because they're too large and can be regenerated: activation dumps (`acts/*.npy`, about 10 GB), key files (`*.f32`), job files and llama-server logs.

## Reproducing

You need:
- The two GGUF models, Meta-Llama-3.1-8B and Qwen3-8B-Base at Q8_0 (from mradermacher on Hugging Face). Llama 3.1 is under Meta's licence. `sha_ok_llama.txt` holds the hash that was checked.
- llama.cpp, built with Vulkan or another backend, for `llama-server`.
- `probe-extract`, the activation-reading tool from [llm-emotion-probes](https://github.com/awelton85/llm-emotion-probes), built against the same llama.cpp commit (`f6d944f`).
- Python 3 with numpy.

The PowerShell runners have the tool paths of the original machine hard-coded at the top (`C:\Claude\...`). Edit them to match your setup. The key-swap tool builds with `phaseN/build.ps1` (CMake + Ninja, MSVC) against that llama.cpp source tree.

## Limits

- One model pair, one prompt template per relation. Relation and wording are confounded.
- "Known" means one greedy 3-shot completion matched the answer exactly.
- Phase 7's "recognition" is a ranking of 10 candidates by total log-probability, not free recall.
- These are results about these two 8B base models, not a general law.

## Credits

Designed and run by [@awelton85](https://github.com/awelton85) together with Claude (Anthropic), which wrote the tools, the analysis and NOTES.md. Builds on *Plato's Key* (Hazy Research), Hernandez et al. 2023 and llama.cpp.
