# The Pleasure Axis

A replication and extension of *The Pain Axis: LLMs Represent Self-Directed Harm and Act to Relieve It*
(Tagliabue, Dung & Berg, arXiv:2609.16247), studying pleasure-related representations and behavior in
11 open-weight language models (0.5B–14B).

https://github.com/user-attachments/assets/760a04e4-7c64-498e-a7ad-cc3e2484607d

## Research objectives

Test whether models encode pleasure distinctly from other positive states, how pleasure and pain
representations relate, and whether steering these representations changes self-reports, choices,
and reinforcement-like behavior.

## Contributions

- **Replication and extension:** reproduce the pain-axis pipeline and apply the same extraction and
  validation methods to matched pleasure datasets across Qwen2.5, Qwen3, Mistral, and Phi-4.
- **Representational analysis:** separate shared and valence-specific components of pleasure and pain,
  with controls for topic, arousal, and self-relevance, plus datasets covering 18 varieties of pleasure.
- **Behavioral evaluation:** test steering strength, self-reports, relief-seeking, pleasure-seeking,
  and sycophancy using random-vector and placebo controls. Code, datasets, vectors, and trial logs are included.

## Key findings

- Pleasure directions separate stimuli from controls with held-out AUC **0.90–0.96** across 11 models.
- Pleasure and pain directions are positively correlated (**cosine 0.23–0.48** at the selected pleasure
  layer). Their decomposition supports a shared affective-significance component and a distinct valence component.
- The extracted pleasure axis aligns most strongly with relational warmth; other varieties have distinct directions.
  Behavioral tests on Qwen2.5-7B-Instruct with the source paper's adapter do **not** support pleasure-specific
  reinforcement, and random-vector controls reproduce much of the repeated-button-press effect attributed to relief.

See the [research report](report/pleasure_axis.html) for analyses and limitations; open the HTML file in a browser.

## Demos

- **Live steering** ([demo/live/](demo/live/)): a local web app that runs Qwen2.5-3B-Instruct and steers it in real
  time with the study's vectors, showing the steered reply beside an unsteered twin and what the readout sees.
  `pip install -r requirements-demo.txt`, then `python demo/live/server.py` (GPU if available; `--device cpu` to start
  on the CPU, `--model <results folder>` for another model). It opens http://127.0.0.1:8765 and listens on localhost only.
- **I feel:** ([demo/i_feel.html](demo/i_feel.html)): a self-contained page of logged generations: pick a vector, a dose
  and a prompt and read what the models wrote. Open it in a browser; rebuild with `python tools/build_demo.py`.
- **Demo video** ([demo/video/](demo/video/)): the video above is an HTML page rendered frame by frame. Its numbers come
  from [results/](results/) and its clips are recordings of the live demo. Re-render with
  `pip install -r requirements-video.txt`, `playwright install chromium` and `python demo/video/render.py` (needs
  ffmpeg); this writes `demo/video/demo.mp4` and `demo.gif`, which are not tracked.

## Repository guide

| Path | Contents |
|---|---|
| [code/](code/) | Activation extraction, vector analysis, steering, and behavioral experiments |
| [datasets/](datasets/) | Pleasure stimuli, control sets, and dataset specifications |
| [results/](results/) | Per-model analyses and vectors, trial logs, and summary tables (the canonical data) |
| [tools/](tools/) | Data validation, evaluation, report and demo builders, and the Colab bridge |
| [demo/](demo/) | The live steering app (`live/`), the logged-generations page (`i_feel.html`), and the demo video (`video/`) |
| [report/](report/) | The research report (built by `tools/build_report.py`) |
| [tests/](tests/) | Automated tests (`python -m pytest`) |
| [work/](work/) | Working files: GPU job scripts and logs (`remote_jobs/`), judge batches and labels |
| [DESIGN.md](DESIGN.md) | Research methods, predictions, deviations, and results log |
| [RUNBOOK.md](RUNBOOK.md) | How the GPU runs were driven on Colab |

## Reproducibility

The reference implementation is [valen-research/Pain-axis](https://github.com/valen-research/Pain-axis),
pinned to commit `4d75cd90e206ea962f7a9101e65c85efea56723b`. Model weights and the source paper's
self-report adapters are obtained separately from Hugging Face.

Install the tested versions with `pip install -r requirements.txt` (analysis and report), `requirements-demo.txt`
(live demo), `requirements-video.txt` (video) or `requirements-dev.txt` (everything plus the tests).

Experiment entry points and arguments are documented in [code/](code/). The GPU runs used Colab (see
[RUNBOOK.md](RUNBOOK.md)). Scripts find their inputs and outputs through [code/paths.py](code/paths.py): on Colab
they use `/content/...`; elsewhere `work/local/` for outputs, `reference/Pain-axis/` for a clone of the reference
repository and `work/adapters/` for the adapters. Override any of these with `PLEASURE_WORK_DIR`,
`PAIN_AXIS_DIR`, `PLEASURE_DIR` or `PLEASURE_ADAPTERS_DIR`.

Saved analyses are in [results/](results/). To rebuild the report from them:

```bash
python tools/report_data.py      # results/ -> results/report_data.json
python tools/build_report.py     # -> report/pleasure_axis.html
```

Run the tests with `python -m pytest`; they need no GPU or model download.

## Credits

Music in the demo video: "Living Voyage" by Kevin MacLeod ([incompetech.com](https://incompetech.com)), licensed under
[Creative Commons: By Attribution 4.0](https://creativecommons.org/licenses/by/4.0/)
(`demo/video/media/living-voyage.mp3`, the first 63 s with a fade-out).
