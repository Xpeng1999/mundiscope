<div align="center">

<img src="docs/assets/brand/mundiscope-logo.png" alt="Mundiscope logo" width="96">

# Mundiscope: MundiLoop v1 & MundiSense v1

**Embodied affective Robot-Use Agent & audio-visual emotion perception by Mundiscope · 洞悉尘世**

Machines that read the room — and answer with a body.

[Project page](https://xpeng1999.github.io/mundiscope/) · [MundiLoop report — HTML](https://xpeng1999.github.io/mundiscope/mundiloop-report/technical_report.html) ([PDF](docs/mundiloop-report/MundiLoop_v1_Technical_Report.pdf)) · [MundiSense report — HTML](https://xpeng1999.github.io/mundiscope/report/technical_report.html) ([PDF](docs/report/MundiSense_v1_Technical_Report.pdf))

[![Mundiscope — MundiLoop & MundiSense](docs/mundiloop-report/figures/fig1_mundiloop_rua_architecture.png)](https://xpeng1999.github.io/mundiscope/)

</div>

This repository hosts the public project page, technical reports, and research evaluation artifacts for **Mundiscope**:

- **MundiLoop v1 (「知微」, Dec 2026)**: A dual-speed embodied affective Robot-Use Agent (RUA) on a physical `WidowX-250S` arm with 30 Hz wrist-camera gaze anchoring, four-modality affective arbitration, a bijective 6-D semantic posture-dial interface (`lean, height, pitch, tilt, gaze, tempo`), `GPT-6.3-Astra` second-act choreography, and a 100 Hz model-external `System 0` kinematic safety layer. Read the [MundiLoop v1 Technical Report (HTML)](https://xpeng1999.github.io/mundiscope/mundiloop-report/technical_report.html) or [PDF](docs/mundiloop-report/MundiLoop_v1_Technical_Report.pdf).
- **MundiSense v1 (`EmotionCore`, Oct 2026)**: Selective audiovisual emotion recognition in Chinese dialogue combining a LoRA-adapted `Qwen2.5-Omni-7B` with Chinese `HuBERT` and `CLIP` temporal specialists, calibrated log-linear fusion, missing-modality routing, and selective abstention. Read the [MundiSense v1 Technical Report (HTML)](https://xpeng1999.github.io/mundiscope/report/technical_report.html) or [PDF](docs/report/MundiSense_v1_Technical_Report.pdf).

The implementation retains the internal name `EmotionCore` and the Python namespace `emotioncore`. The public model name is **MundiSense v1**.

## Watch the system

[![MundiSense v1 demo: original footage, saved module outputs and a schematic of the H3 system](docs/demo/MundiSense_v1_cover.png)](https://xpeng1999.github.io/mundiscope/#sense)

The **1 min 44 s** MundiSense v1 film replays **eight selected, saved model examples** at 1080p / 30 fps, with original source audio: six EmotionTalk cases and two CH-SIMS v2 film clips. Seven live physical-hardware emotion demonstrations for **MundiLoop v1** are playable directly on the [interactive project page](https://xpeng1999.github.io/mundiscope/#feel).

- [Interactive 7-emotion hardware showcase (MundiLoop)](https://xpeng1999.github.io/mundiscope/#feel)
- [MundiSense v1 perception film](https://xpeng1999.github.io/mundiscope/#sense)
- [Download MundiSense v1 film MP4](https://xpeng1999.github.io/mundiscope/demo/MundiSense_v1_demo.mp4)

This is an edited replay of recorded predictions, **not live inference**. The 3D network and reveal timing are explanatory animation, not neural activations or measured output timestamps. The selected cases are not a random evaluation sample. CH-SIMS provides sentiment annotations; the film does not invent seven-class ground truth for those clips.

## Model structure

The default **H3** path combines three seven-class probability vectors:

| Component | Role |
| --- | --- |
| **Q_AV** | Audio-video predictions from LoRA-adapted Qwen2.5-Omni-7B |
| **A3** | Frozen Chinese HuBERT large encoder with a trained temporal attention head |
| **V2** | Frozen CLIP ViT-L/14 visual encoder with a trained temporal attention head |

A frozen decision layer fuses and calibrates the component probabilities, applies a neutral operating point, and returns a label or rejects the prediction. Missing-modality routes are defined separately. If a second face track competes strongly with the target, the system rejects; this gate does not establish who is speaking.

The label space is **neutral, joy, sadness, anger, fear, disgust and surprise**. Outputs describe evidence in the recording, not private thoughts, intentions or a medical diagnosis.

[![MundiSense v1 Modality-Adaptive Omni-MLLM Architecture](docs/report/figures/fig1_architecture.png)](docs/report/figures/fig1_architecture.png)

## Results, with their denominators

| Task and evaluation | Result | Population and condition |
| --- | --- | --- |
| Seven-class recognition · EmotionTalk R3 | **Macro-F1 0.645** | 1,929 test utterances; H3 OP-N, no threshold rejection |
| Automatic speech segmentation · EmotionTalk R4 | **Macro-F1 0.624**; **87.66%** coverage | 1,929 test utterances in constructed dialogue-duration streams |
| Sentiment transfer · CH-SIMS v2 test | **Pearson r 0.792**, 95% CI **0.756–0.829** | 976 media-available clips of 1,034 total; source-video cluster bootstrap |

These are different tasks and metrics, not a single “accuracy” score.

- At fixed **OP-R90**, EmotionTalk R3 macro-F1 is **0.642** at **88.49%** coverage; rejections remain in the F1 denominator. The R3 complete-utterance comparison does not apply the multi-face gate.
- For CH-SIMS v2, the all-clip correlation is **0.761**, including unavailable media. Non-neutral binary accuracy is **81.89%** over **911** clips, with unavailable media counted as errors. Fixed OP-R90 accepts **645/1,034** clips (**62.38%** coverage), with accepted-clip Pearson **0.810**. R90 names the development-calibrated threshold, not a coverage guarantee in a new domain.
- The film's final **0.649** macro-F1 result belongs to the separate **R4 correct-boundary** evaluation on 1,929 utterances; it is not the automatic-VAD result and is not an accuracy computed on the eight demo cases.

**Streaming latency.** In a three-hour recorded-stream replay on an RTX 5090 32 GB workstation, annotated utterance end → last overlapping event output is **3.11 s P50 / 11.02 s P95**. Planned VAD endpoint → output is **2.21 s / 2.80 s**. The first definition includes waiting for merged or split speech segments; neither is a natural-user first-feedback benchmark. The wall-clock/media ratio is **1.001**, backlog P95 **0.998 s**, and process memory grew **11.04%** after the 10-minute warm-up over the observed run.

For protocols, intervals, baselines and limitations, read the [MundiSense v1 technical report (PDF)](docs/report/MundiSense_v1_Technical_Report.pdf) ([HTML](https://xpeng1999.github.io/mundiscope/report/technical_report.html)), the [MundiLoop v1 technical report (PDF)](docs/mundiloop-report/MundiLoop_v1_Technical_Report.pdf) ([HTML](https://xpeng1999.github.io/mundiscope/mundiloop-report/technical_report.html)), and the [interactive benchmark & ablation explorer](https://xpeng1999.github.io/mundiscope/#bench).

## External benchmarks & controlled paradigm ablations

Evaluated across **15 external flagship models and reasoning backbones** without retraining:

| Benchmark & scope | Result | External comparison & architectural finding |
| --- | --- | --- |
| **MS-Bench** · `ET-test` (`N = 1,929` unseen-speaker turns) | **64.57%** (`OP-A`) / **69.35%** (`R90` accepted) Macro-F1; **51.66%** Hard-3 F1; **ECE-15 3.12%**; **AURC 0.1094** | **+20.14 pt** full (**+24.92 pt** accepted) Macro-F1 over strongest external Omni MLLM (`HumanOmni-7B`, `44.43%`), beating `R1-Omni-0.5B` (`39.92%`), `emotion2vec+ + EmotiEffLib` (`36.26%`), `MiniCPM-o 2.6` (`34.73%`), `Qwen2.5-Omni-7B` (`33.56%`), and unimodal SER/FER specialists |
| **MS-Bench** · `CH-SIMS v2` lockbox (`N = 1,034` clips) | **Pearson r = 0.7923** (all) / **0.8100** (selective gate); **0.0%** multi-face blind emission | Outperforms `HumanOmni-7B` (`0.6728`), `emotion2vec+ + EmotiEffLib` (`0.6452`), `Qwen2.5-Omni-3B/7B` (`0.629`/`0.625`), `R1-Omni-0.5B` (`0.625`), and eliminates **257-clip** multi-face false emission (`100.0% → 0.0%`) |
| **MS-4** · 5-tier guardrail ablation (`ET-test`) | **ECE-15**: `5.29%` (`Q_mix`) → `16.51%` (naive 3-expert avg) → **3.12%** (`OP-A`); **NeuFPR 4.62%** (`OP-N05`) | Temperature + prior calibration recovers a **3.1×** calibration collapse from naive ensembling by **5.3×** |
| **ML-1 & ML-4** · 360 physical-regime HRI turns | **73.89%** action accuracy (`70.68%` 7-class F1); **0.0%** servo-noise FP; **100%** interrupt & KnowNo recall | **+16.67 to +31.95 pt** over 11 external Omni/SER/FER models (`41.94%–57.22%`); leave-one-out ablation confirms causal contribution of H3 prior (`−17.78 pt`), embodied guards (`−3.06 pt`), SenseVoice cues (`−2.78 pt`), and pre-norm RMS (`0%` vs `3.3%` sigh→anger flip) |
| **ML-2** · 6 reasoning backbones × 3 action spaces (`1,260` episodes) | **100.0%** kinematic safety & **0.00°** terminal gaze drift across **all 6 backbones** (`78.6%–100%` pose separability) | Across `DeepSeek-V3`, `DeepSeek-R1`, `Qwen3-14B/8B`, and `Qwen2.5-Omni/VL-7B`, `Direct-Joint` suffers `17.9°–51.1°` gaze drift & collisions (`47.1%` safe on `Qwen3-14B`); `MundiLoop-RUA` speeds up `DeepSeek-R1` planning **7.9×** (`19.67 s → 2.49 s`) |
| **ML-3** · Dual-speed $C^1$ scheduling & 100 Hz live preemption | **0.042 s** (VAD glance) / **0.666 s** (AV reflex) TTFM; **150.2 rad/s³** P95 jerk; **5.38 ms** mean preemption (`3.50 mm` slip) | Masks `1.63–6.60 s` sequential LLM freeze, reduces naive async splice jerk (`9,557 rad/s³`) by **63×**, and passes `< 50 ms` live interruption budget in **30/30** trials (`P95 = 9.33 ms`) |

## Quick start

**View the release locally.** No model download or Python package installation is needed to browse the page, videos and reports:

```bash
git clone https://github.com/Xpeng1999/mundiscope.git
cd mundiscope
python3 scripts/serve_release.py
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000).

**Explore the research implementation.** Start with the [original X01 setup and reproduction notes](docs/X01_REPRODUCTION.md), [frozen configuration and runtime handoff](docs/X07_HANDOFF.md), and [streaming implementation](src/emotioncore/x06b/). The original X01 README is preserved with its historical scope. Experiment reports retain their original execution and review history.

Full inference requires separately obtained pretrained assets and dataset permissions, a compatible pinned environment, and the documented server paths and frozen receipts. Existing experiment entry points target registered corpora and bounded run directories; they are not a general-purpose video-upload API. Model weights and training datasets are **not distributed in this release**.

## Scope and limitations

- **Population:** EmotionTalk test contains four speakers. Recorded-data performance does not establish generalization to natural users, accents, microphones or lighting.
- **Attribution:** multi-face rejection is a guard, not active-speaker identification. Multi-person conversation remains outside the demonstrated scope.
- **Runtime:** the workstation replay does not establish mobile or robot-device performance, a live camera service, or six-hour stability.
- **Interpretation:** expression estimates are uncertain observations. They do not establish a person's inner state or a clinical condition.
- **Permissions:** pretrained assets, datasets and film footage retain their original rights and restrictions. Some research datasets carry non-commercial terms; publication of this repository does not grant a commercial license to them. See the [data registry](docs/DATA_REGISTRY.md) and report.

## The Mundiscope direction

| Stage | Purpose | Status |
| --- | --- | --- |
| **Sense** | Audio-visual expression perception, uncertainty and timestamped outputs | Implemented in **MundiSense v1** |
| **Express** | Gaze-anchored 6-D posture dials, dual-speed RUA choreography, and 100 Hz S0 safety on physical hardware | Implemented in **MundiLoop v1** |
| **Remember** | Cross-session episodic interaction memory and object-assisted follow-through | Rolling turn log active in MundiLoop v1; long-horizon assistance next |

## Release files and research map

| Material | Link |
| --- | --- |
| Project page and interactive demos | [GitHub Pages](https://xpeng1999.github.io/mundiscope/) |
| MundiLoop v1 technical report | [PDF](docs/mundiloop-report/MundiLoop_v1_Technical_Report.pdf) · [HTML](https://xpeng1999.github.io/mundiscope/mundiloop-report/technical_report.html) · [Markdown](docs/mundiloop-report/technical_report.md) · [LaTeX](docs/mundiloop-report/latex/main.tex) |
| MundiSense v1 technical report | [PDF](docs/report/MundiSense_v1_Technical_Report.pdf) · [HTML](https://xpeng1999.github.io/mundiscope/report/technical_report.html) · [Markdown](docs/report/technical_report.md) · [LaTeX](docs/report/latex/main.tex) |
| MundiSense v1 demo MP4 | [Download](https://xpeng1999.github.io/mundiscope/demo/MundiSense_v1_demo.mp4) |
| Reproduction and provenance | [Original X01 notes](docs/X01_REPRODUCTION.md) |
| Frozen benchmark | [Benchmark v1.1](docs/BENCHMARK_v1.1.md) |
| Data sources and restrictions | [Data registry](docs/DATA_REGISTRY.md) |
| Recorded stream evaluation | [X06b report](experiments/X06b_realtime/REPORT.md) |
| Runtime configuration | [X07 handoff](docs/X07_HANDOFF.md) |

---

**MUNDISCOPE · 洞悉尘世**  
*See into what's felt.*
