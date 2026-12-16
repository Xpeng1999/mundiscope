# MundiSense v1: Selective Audiovisual Emotion Recognition in Chinese Dialogue

**Mundiscope Research**

## Abstract

An audiovisual emotion recognizer must determine which signals to combine, when to withhold a prediction, and which speech interval a label describes. We present MundiSense v1, a seven-class system for Chinese dialogue that combines an adapted multimodal language model with temporal speech and face specialists. A log-linear decision layer separates the neutral operating point from the confidence threshold for abstention. We compare twelve external configurations on 1,929 EmotionTalk utterances from four unseen speakers and evaluate sentiment transfer on the 1,034-clip CH-SIMS v2 test set. At full coverage, the deployed neutral operating point achieves 64.51% macro-F1. The strongest external configuration reaches 44.43%. A five-tier ablation with frozen predictions shows that probability averaging improves recognition while increasing calibration error from 5.29% to 16.51%. Calibrated fusion reduces this error to 3.12%. Selective prediction retains 88.49% of turns and attains 69.35% macro-F1 on accepted turns. A fixed valence projection correlates with sentiment at 0.7923 across 976 available clips. In continuous dialogue, automatic segmentation reduces macro-F1 from 0.6487 to 0.6240. During a three-hour replay, the 95th percentile of input lag is 1.00 s, while completion takes 11.02 s at the same percentile. These results distinguish decision errors from delays introduced by segment boundaries.

## 1. Introduction

A brief negative response can occur between two neutral turns. A detector that merges the three intervals presents a classifier with a different task from the one defined by the annotation. A detector that splits the response can separate facial movement from the stressed syllable. Both errors persist even when the classifier processes every incoming frame on time.

MundiSense treats the input interval and the decision to emit a label as explicit parts of audiovisual inference. A general multimodal model captures joint evidence from speech and face motion. Specialist encoders retain separate estimates for each signal. Their common output space permits a direct comparison between adding an expert, changing the neutral decision threshold, and withholding an uncertain response.

We study Chinese dialogue because EmotionTalk supplies utterance-level multimodal expression labels [[1](#ref-1)], while CH-SIMS v2 provides a separate test of signed sentiment [[2](#ref-2)]. We quantify how much sentiment information a fixed projection of the seven expression probabilities retains.

### Summary of contributions

- We construct a modality-adaptive ensemble with a shared probability interface and separate operating rules for label selection and abstention.
- We compare twelve external configurations on held-out dialogue and examine five decision tiers without retraining the experts.
- We isolate the effects of expert composition, selective prediction, and automatic segmentation through matched comparisons.
- We evaluate a frozen sentiment projection across corpora and decompose streaming delay into input lag, post-endpoint processing, and utterance completion.

## 2. Related Work

EmotionTalk provides joint expression labels, while CH-SIMS v2 measures sentiment even when modalities disagree [[1](#ref-1), [2](#ref-2)]. Speech specialists such as SenseVoiceSmall and emotion2vec+ [[3](#ref-3), [4](#ref-4)] and facial models from EmotiEffLib and LibreFace [[5](#ref-5), [6](#ref-6)] provide separate estimates. We test whether averaging their outputs recovers the performance of a jointly trained system.

Qwen2.5-VL models visual context [[7](#ref-7)]. Qwen2.5-Omni, R1-Omni, HumanOmni and MiniCPM-o can also use speech [[8](#ref-8), [9](#ref-9), [10](#ref-10), [11](#ref-11)]. Our approach combines an adapted audiovisual query with temporal heads on frozen HuBERT and CLIP features [[12](#ref-12), [13](#ref-13)].

Calibration measures agreement between confidence and correctness [[14](#ref-14)]. Selective classification trades coverage for lower risk on accepted inputs [[15](#ref-15)]. We assess confidence at the selected class and count missed labels over the full cohort.

## 3. Problem Formulation and System Architecture

For a target interval, let $A$ denote mono speech, $V$ a tracked sequence of face crops, and $\mathcal{C}$ the set of neutral, joy, sadness, anger, fear, disgust, and surprise. The system returns a distribution $p$ over $\mathcal{C}$, the active route, and a decision in $\mathcal{C}\cup\{\bot\}$, where $\bot$ denotes abstention. The annotation target is the multimodal expression assigned to the interval.

![Figure 1](figures/fig1_architecture.png)

**Figure 1.** MundiSense v1 multimodal architecture and selective inference. Speech and tracked face crops feed an NF4/LoRA-adapted Qwen2.5-Omni-7B backbone alongside temporal HuBERT-Large (A3) and CLIP ViT-L/14 (V2) specialists, whose seven-class probabilities pass through route-selected calibrated log-linear fusion into a decoupled neutral-offset abstention gate and a parameter-free valence projection.

The audiovisual route H3 uses one audiovisual query and two specialists. The speech route $H_A$ evaluates an audio query and A3. The visual route $H_V$ combines a visual query, V2, and the auxiliary facial expert V1. The system abstains when both inputs are absent or when the second track score reaches half the leading score. This last rule isolates ambiguity about the target from uncertainty about its expression.

## 4. Methodology

### 4.1 Parameter-efficient adaptation and temporal pooling

We adapt Qwen2.5-Omni-7B with low-rank updates to the language attention and visual blocks [[16](#ref-16), [17](#ref-17)]. The base uses NF4 double quantization with BF16 computation. We freeze the audio tower. Training alternates audiovisual, audio-only, and silent visual examples so the same adapter, $Q_{\mathrm{mix}}$, can serve all three routes.

The training corpora have different label sets. MER2026 includes worried and omits fear and disgust. For its first label token $y$, we restrict the softmax to the six native label tokens $\mathcal{M}$. With token logits $u$, the loss for this position is

$$
\ell_{\mathrm{MER},1}=-u_y+\log\sum_{k\in\mathcal{M}}\exp(u_k).
\tag{1}
$$

Remaining target tokens use ordinary vocabulary cross-entropy. EmotionTalk retains the original token objective. The specialist heads apply corpus masks to an eight-class vocabulary and renormalize over the seven EmotionTalk classes at inference.

A3 uses a learned weighted mixture of four Chinese HuBERT-Large layers. V2 processes face crops with CLIP ViT-L/14. Each specialist normalizes its features, pools the sequence with temporal attention, and predicts classes through a 256-unit hidden layer with GELU and dropout. Training the temporal heads allows the contribution of a short cue to vary within the interval.

### 4.2 Log-linear fusion and selective decisions

Let $p_{m,c}$ denote the probability assigned to class $c$ by expert $m$ on route $r$. We estimate nonnegative weights and centered biases by regularized negative log-likelihood. The frozen H3 fit uses unit temperature. Its logits and probabilities are

$$
z_c=\sum_{m\in r}w_m\log\bigl(\max(p_{m,c},10^{-12})\bigr)+b_c-\overline b,
 \qquad p_c=\frac{\exp(z_c)}{\sum_{j\in\mathcal C}\exp(z_j)}.
\tag{2}
$$

The H3 weights are 0.5770, 0.3915, and 0.2995 for $Q_{AV}$, A3, and V2. The fit allows their sum to vary. OP-N selects a label by shifting the neutral log score. The confidence gate reads the original probability at the selected index.

$$
c^*=\arg\max_{c\in\mathcal C}\{\log p_c+\beta_r\mathbf{1}[c=\mathrm{neutral}]\},
 \qquad
 \widehat y=\begin{cases}c^*&p_{c^*}\geq\tau_r,\\ \bot&\text{otherwise.}\end{cases}
\tag{3}
$$

The neutral offset targets a 15% neutral-to-expressive error rate on the fitting set. H3 uses $\beta_r=-0.05949$ and an R90 confidence threshold of 0.4616846. The visual-only route uses R80 at 0.4338157. The suffix indicates the target percentage of accepted development examples. Setting the offset to zero recovers the ordinary argmax.

### 4.3 Fixed valence projection

We transfer the distribution to a scalar score without fitting a regression head.

$$
s=p_{\mathrm{joy}}-p_{\mathrm{anger}}-p_{\mathrm{disgust}}-p_{\mathrm{fear}}-p_{\mathrm{sadness}}.
\tag{4}
$$

Neutral and surprise contribute zero signed weight. The score can approach zero through either weak affective evidence or opposing class probabilities.

## 5. Experimental Setup

### 5.1 Data partitioning and estimation

The development protocol separates the speakers used for final training from those used to set operating thresholds. In the architecture comparison, five outer folds cover 15 speakers. For deployment, the final model holdout (FMH) contains three of these speakers. The other twelve contribute 13,100 training utterances. Four additional speakers form ET-test.

![Figure 2](figures/fig2_protocol.png)

**Figure 2.** Cohort structure. Counts separated by a slash denote utterances and speakers. FMH is a subset of development. Fusion combines out-of-fold (OOF) predictions with FMH, while the final decision thresholds use FMH alone. The sentiment test uses the frozen projection.

The final adapter sees 13,100 EmotionTalk and 4,693 stratified MER2026 records per epoch for two epochs. The language adapter has rank 16 and scale parameter 32. The visual adapter uses rank 8 and scale parameter 16. AdamW uses a language learning rate of $5\times10^{-5}$, a visual rate one fifth as large, 5% warmup, cosine decay, and effective batch size eight. Checkpoint selection uses 700 development examples evaluated every quarter epoch.

The final specialist heads train on all 9,386 deduplicated MER2026 clips plus the 12-speaker subset. Training lasts six epochs for A3, twelve for V2, and four for V1. The fusion fit combines 6,533 two-fold OOF predictions and 3,266 FMH predictions, spanning nine speakers.

### 5.2 Evaluation units and uncertainty

Seven-class macro-F1 averages class F1 with equal weights. A rejection contributes a false negative for its true class. Coverage divides accepted predictions by all inputs. Selective risk measures the fraction of errors among accepted predictions. Neutral false positives are neutral annotations assigned an expressive label.

We evaluate reference clips with ambiguity and modality gates disabled, then compare two segmentations of the same target-person stream with the full routing policy. For the stress replay, the system processes four short-gap streams in arrival order. The three protocols isolate classification, segmentation, and scheduling.

For architecture comparisons, 2,000 bootstrap replicates resample whole development speakers. For sentiment transfer, 2,000 replicates resample source videos before applying availability or label filters. We use percentile intervals to retain within-cluster dependence.

## 6. Experimental Results and Analysis

### 6.1 Expert composition and operating points

The audiovisual query alone scores 0.6330 macro-F1 in cross-validation. Adding A3 and V2 raises the score to 0.6517. The five-component reference adds an audio query and V1, reaching 0.6547. We select H3 because the extra query closes only a 0.0030 gap. The reference exceeds the strongest specialist ensemble by 0.0238, with a paired 95% speaker interval of 0.0118 to 0.0410.

![Figure 3](figures/fig3_ablation.png)

**Figure 3.** Expert composition and selection. Left, development OP-N estimates with 95% speaker-cluster intervals. Right, the out-of-fold risk curve and two ET-test operating points. The dashed segment joins the observed endpoints.

The development comparison uses the earlier EmotionTalk adapter. The deployment fit replaces it with the mixed-corpus adapter and new specialist heads. On ET-test with the calibration pipeline, H3 obtains 0.6598 macro-F1 and 0.0311 selected-label expected calibration error. The current streaming front end changes the face inputs, so we report its clip results separately.

**Table 1.** Current runtime on 1,929 ET-test utterances. Coverage includes rejected inputs in its denominator. The two stream rows retain the complete routing policy.

| Condition | Macro-F1 | Coverage | Accepted |
| :--- | ---: | ---: | ---: |
| Isolated clips, OP-N | 0.6451 | 100.00% | 1,929 |
| Isolated clips, R90 | 0.6418 | 88.49% | 1,707 |
| Stream, reference boundaries | 0.6487 | 89.01% | 1,717 |
| Stream, automatic boundaries | 0.6240 | 87.66% | 1,691 |

R90 withholds 222 decisions and reduces full-cohort F1 by 0.0033 relative to OP-N. This small shift reflects the competing effects of removing false positives and losing correct labels. In a separate paired comparison, changing the earlier clip front end to the current one reduces OP-N by 0.0109 (95% paired utterance interval $[-0.0206,-0.0021]$).

### 6.2 Sensitivity to utterance boundaries

The dialogue replay preserves the duration of intervening turns and adds pauses at speaker changes. We average component probabilities by overlap with each reference turn before applying the decision layer. This fixes the evaluation unit across segmentations.

![Figure 4](figures/fig4_boundaries.png)

**Figure 4.** Class F1 under reference and automatic boundaries. Alignment counts refer to reference turns. Both denotes turns affected by splitting and merging. Neutral FPR is the rate of expressive predictions on neutral turns.

The face pipeline samples at 5 frames/s and runs YuNet at half resolution before extracting original-resolution crops. The FSMN voice activity detector uses a 0.3 threshold and 0.4 s minimum silence. Automatic segmentation reduces macro-F1 by 0.0247. Sadness declines from 0.630 to 0.490, whereas fear increases from 0.638 to 0.658. Neutral false positives fall from 11.24% to 10.74%. The principal loss is concentrated in specific expressive classes.

Of 1,929 turns, 659 undergo a merge, a split, or both. Replacing predictions for these turns with their reference-boundary counterparts yields 0.6497 macro-F1. This diagnostic localizes the aggregate decline to changes in the observation interval.

**Table 2.** Automatic segmentation by alignment type. Each row uses the same seven classes. Group-specific scores depend on the class composition within the group.

| Alignment | Turns | Coverage | Macro-F1 |
| :--- | ---: | ---: | ---: |
| One-to-one | 1,270 | 88.43% | 0.6593 |
| Merged only | 297 | 87.21% | 0.5443 |
| Split only | 235 | 83.83% | 0.5637 |
| Merged and split | 127 | 88.19% | 0.5461 |

The split-only group has the lowest coverage, while the merged-only group has the lowest macro-F1. Short fragments can remove evidence needed to cross the confidence threshold. Merging can instead leave a confident decision that describes only part of a longer segment. These observations motivate separate tests of endpoint timing and within-segment changes in expression.

### 6.3 Cross-corpus sentiment transfer

![Figure 5](figures/fig5_transfer.png)

**Figure 5.** Transfer and replay. Correlation intervals resample source videos. H3 and the audio route use 976 clips, the visual route 967. Latency rows distinguish processing, scheduled output, and completion of the last overlapping result. Input lag is shown for the full replay and each half.

The CH-SIMS v2 test contains 1,034 clips from 142 videos. H3 achieves $r=0.7923$ on available clips and $r=0.7613$ when missing inputs receive the uniform fallback. The audio route reaches 0.7631 on the matched subset. Binary accuracy is 81.89% over 911 nonzero annotations, counting missing inputs as errors. The gate accepts 645 clips, rejects 257 for competing faces and 74 for low confidence, and encounters 58 unavailable inputs. Coverage is 62.38% overall and 89.71% among the 719 available clips without competing tracks.

### 6.4 Throughput and completion latency

On an RTX 5090, the stress replay processes 10,755.08 s of media in 10,766.42 s and produces 1,933 events. First-half and second-half input lag at the 95th percentile are 1.007 and 0.997 s. From a scheduled endpoint, output takes 2.21 s at the median and 2.80 s at the 95th percentile. From the end of a reference turn to the last overlapping output, the corresponding times are 3.11 and 11.02 s. All 417 completion delays above five seconds involve merging. A stable input queue can therefore coexist with a long wait for a segment to close.

**Table 3.** Elapsed time to output in the short-gap replay. Completion uses the last output overlapping a reference turn. The one-to-one subset contains 811 turns.

| Timing origin | P50 (s) | P95 (s) |
| :--- | ---: | ---: |
| Actual VAD processing endpoint | 1.66 | 1.87 |
| Scheduled VAD endpoint | 2.21 | 2.80 |
| Reference end, all turns | 3.11 | 11.02 |
| Reference end, one-to-one | 2.85 | 3.51 |

### 6.5 External multimodal and specialist baselines

We evaluate twelve external configurations on the same four unseen speakers. Two use speech, two use facial expressions, and one averages emotion2vec+ large and EmotiEffLib-B0. LibreFace uses RepVGG. The video model is Qwen2.5-VL-7B-Instruct. Audiovisual comparisons include Qwen2.5-Omni at 3B and 7B, R1-Omni-0.5B, HumanOmni-7B and MiniCPM-o 2.6 (8B). The two 7B Omni rows vary the input crop. We use the face-matched configuration for transfer.

Hard-3 averages F1 over fear, disgust and surprise. Neutral FP uses accepted neutral turns as its denominator. We bin confidence into 15 equal intervals for ECE and average the error rates of all confidence-ranked prefixes for AURC. These two diagnostics use scores before abstention.

**Table 4.** External comparison. F1, Hard-3, neutral false positives (FP) and calibration error (ECE) are percentages. Intervals use 2,000 utterance bootstrap samples. The final column reports Pearson correlation on accepted CH-SIMS v2 clips.

| System | F1 | 95% CI | Hard-3 | FP | ECE | AURC | $r$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SenseVoiceSmall | 24.56 | [22.8, 26.4] | 0.80 | 4.12 | 37.22 | 0.3546 | 0.4246 |
| emotion2vec+ L | 34.01 | [31.8, 36.2] | 13.88 | 38.45 | 36.27 | 0.3626 | 0.5169 |
| EmotiEffLib-B0 | 26.45 | [24.5, 28.3] | 20.17 | 48.81 | 16.22 | 0.6912 | 0.5732 |
| LibreFace | 29.09 | [27.4, 30.7] | 10.25 | 23.10 | 10.74 | 0.4798 | 0.5581 |
| Late fusion | 36.26 | [33.9, 38.6] | 17.29 | 38.20 | 6.97 | 0.3380 | 0.6452 |
| VL-7B | 22.30 | [20.4, 24.0] | 9.60 | 7.74 | 31.39 | 0.4362 | 0.5609 |
| Omni-3B | 28.58 | [26.6, 30.5] | 11.22 | 26.47 | 4.22 | 0.3717 | 0.6287 |
| Omni-7B raw | 33.56 | [32.2, 35.0] | 0.00 | 31.84 | 12.63 | 0.3127 | n/a |
| Omni-7B face | 21.96 | [19.7, 24.0] | 12.05 | 1.75 | 28.87 | 0.3491 | 0.6252 |
| R1-Omni | 39.92 | [37.6, 42.2] | 27.73 | 60.05 | 28.75 | 0.4479 | 0.6245 |
| HumanOmni | 44.43 | [42.3, 46.6] | 24.27 | 33.83 | 23.20 | 0.2615 | 0.6728 |
| MiniCPM-o | 34.73 | [32.4, 37.0] | 23.49 | 68.91 | 17.41 | 0.4762 | 0.5768 |
| H3 OP-A | 64.57 | [62.0, 67.1] | 51.66 | 16.98 | 3.12 | 0.1094 | 0.7923 |
| H3 OP-N | 64.51 | [61.9, 67.0] | 51.45 | 17.60 | 3.37 | 0.1094 | 0.7923 |
| H3 OP-N05 | 60.92 | [58.1, 63.6] | 46.02 | 4.62 | 3.67 | 0.1102 | 0.7923 |
| H3 R90 | 64.18 | [61.4, 66.7] | 50.32 | 13.03 | 3.37 | 0.1094 | 0.8100 |

HumanOmni leads the external systems in macro-F1. The paired OP-N advantage is 20.09 percentage points (95% interval 17.25 to 22.75). The largest external Hard-3 score comes from R1-Omni, which also assigns expressive labels to 60.05% of neutral turns. Cropping the 7B Omni input reduces neutral errors by 30.09 points and increases Hard-3 F1 by 12.05 points, yet lowers overall macro-F1 by 11.60 points.

On CH-SIMS v2, all eleven external configurations with transfer results emit a label on every one of the 257 competing-face clips. The selective system withholds all 257. Its correlation of 0.8100 uses 645 accepted clips. The comparison at full media availability is 0.7923 for H3 and 0.6728 for HumanOmni. Selection changes the population on which correlation is measured.

![Figure 6](figures/fig6_external_baselines.png)

**Figure 6.** External evaluation. The dotted frontier maximizes full-cohort accuracy at a given accepted-neutral error budget. Hard-3 averages three class scores. Curves show errors among the most confident turns. Transfer intervals resample source videos on available clips. The selective point uses the accepted subset.

### 6.6 Decision-layer guardrail ablation

We hold expert predictions fixed across five tiers. Starting from the mixed-corpus query, an equal average with A3 and V2 gains 3.50 points of macro-F1. Its ECE increases by a factor of 3.1. Log-linear fusion with fitted weights and class biases reduces ECE by a factor of 5.3 while adding 0.28 points of F1. The deployed temperature remains one.

**Table 5.** Decision layers on 1,929 turns. Full and kept denote macro-F1 on all and accepted turns. The first six metrics are percentages. Lower Brier scores and smaller areas under the risk–coverage curve indicate better predictions.

| Tier | Cov. | Full | Kept | Hard-3 | FP | ECE | Brier | AURC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1  Single query | 100.00 | 60.79 | 60.79 | 46.08 | 19.60 | 5.29 | 0.4026 | 0.1278 |
| 2  Mean | 100.00 | 64.29 | 64.29 | 51.58 | 20.72 | 16.51 | 0.4342 | 0.1191 |
| 3  OP-A | 100.00 | 64.57 | 64.57 | 51.66 | 16.98 | 3.12 | 0.3721 | 0.1094 |
| 4a  OP-N | 100.00 | 64.51 | 64.51 | 51.45 | 17.60 | 3.37 | 0.3721 | 0.1094 |
| 4b  OP-N05 | 100.00 | 60.92 | 60.92 | 46.02 | 4.62 | 3.67 | 0.3721 | 0.1102 |
| 5  R90 | 88.49 | 64.18 | 69.35 | 50.32 | 13.03 | 3.37 | 0.3721 | 0.1094 |

OP-N05 cuts neutral FP to 4.62% at a cost of 3.59 F1 points relative to OP-N. Applying R90 to OP-N yields a false positive rate of 13.03% among accepted neutral turns and 11.86% over all neutral turns.

## 7. Discussion and Limitations

The architecture comparison covers 15 development speakers and the final expression test covers four. Speaker resampling preserves repeated observations within a speaker, but uncertainty about new recording environments remains substantial. FMH contributes to checkpoint selection and calibration. Its scores characterize development choices. The earlier comparison of recipes used CH-SIMS validation, and validation and test share some source videos. The transfer experiment measures a fixed decision rule on held-out clips.

The external comparison measures performance under each release configuration. H3 uses target-domain supervision, whereas the external systems run without adaptation. The utterance intervals condition on the four test speakers. They quantify variation across turns within this test set and cannot resolve uncertainty across new speakers. Figures 5 and 6 report separate video bootstrap runs from the original transfer evaluation and the external comparison, respectively.

The stream construction excludes competing voices. A second face is a cue to ambiguity, while speaker attribution requires an audiovisual association test. A natural recording study should vary microphone distance, overlapping speech, and off-axis views, with errors reported separately for attribution and expression.

The replay met the backlog criterion and missed the original wall-time, scheduled-latency, and memory-growth thresholds. A practical next experiment would compare incremental outputs against the final segment decision. Measuring the frequency and duration of subsequent revisions would quantify the latency cost of waiting for a stable label.

## 8. Conclusion

Calibrated fusion reduces the error in confidence estimates that accompanies simple averaging. H3 retains most of the development performance of a five-component ensemble while using one multimodal query. The stream experiments identify two separate costs of merging. It alters the evidence used for recognition and delays completion of earlier turns. Evaluating both effects gives a more informative account of interaction latency than inference time alone.

## References

<span id="ref-1"></span>\[1\] Haoqin Sun, Xuechen Wang, Jinghua Zhao, et al. EmotionTalk: An interactive Chinese multimodal emotion dataset with rich annotations. *arXiv preprint arXiv:2505.23018*, 2025.

<span id="ref-2"></span>\[2\] Y. Liu et al. Make acoustic and visual cues matter: CH-SIMS v2.0 dataset and AV-Mixup consistent module. In *International Conference on Multimodal Interaction*, 2022.

<span id="ref-3"></span>\[3\] Keyu An, Qian Chen, Chong Deng, et al. FunAudioLLM: Voice understanding and generation foundation models for natural interaction between humans and LLMs. *arXiv preprint arXiv:2407.04051*, 2024.

<span id="ref-4"></span>\[4\] Ziyang Ma, Zhisheng Zheng, Jiaxin Ye, et al. emotion2vec: Self-supervised pre-training for speech emotion representation. *arXiv preprint arXiv:2312.15185*, 2023.

<span id="ref-5"></span>\[5\] Andrey Savchenko and Egor Churaev. EmotiEffLib: Towards efficient multimodal emotion analysis. In *ACM Multimedia*, 2026.

<span id="ref-6"></span>\[6\] Di Chang, Yufeng Yin, Zongjian Li, Minh Tran, and Mohammad Soleymani. LibreFace: An open-source toolkit for deep facial expression analysis. In *IEEE/CVF Winter Conference on Applications of Computer Vision*, 2024.

<span id="ref-7"></span>\[7\] Shuai Bai, Keqin Chen, Xuejing Liu, et al. Qwen2.5-VL technical report. *arXiv preprint arXiv:2502.13923*, 2025.

<span id="ref-8"></span>\[8\] Jin Xu, Zhifang Guo, Jinzheng He, et al. Qwen2.5-Omni technical report. *arXiv preprint arXiv:2503.20215*, 2025.

<span id="ref-9"></span>\[9\] Jiaxing Zhao, Xihan Wei, and Liefeng Bo. R1-Omni: Explainable omni-multimodal emotion recognition with reinforcement learning. *arXiv preprint arXiv:2503.05379*, 2025.

<span id="ref-10"></span>\[10\] Jiaxing Zhao, Qize Yang, Yixing Peng, et al. HumanOmni: A large vision-speech language model for human-centric video understanding. *arXiv preprint arXiv:2501.15111*, 2025.

<span id="ref-11"></span>\[11\] OpenBMB. MiniCPM-o 2.6. Hugging Face model card, openbmb/MiniCPM-o-2_6, 2025.

<span id="ref-12"></span>\[12\] Wei-Ning Hsu, Benjamin Bolte, Yao-Hung Hubert Tsai, Kushal Lakhotia, Ruslan Salakhutdinov, and Abdelrahman Mohamed. HuBERT: Self-supervised speech representation learning by masked prediction of hidden units. *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, 29:3451–3460, 2021.

<span id="ref-13"></span>\[13\] Alec Radford, Jong Wook Kim, Chris Hallacy, et al. Learning transferable visual models from natural language supervision. In *International Conference on Machine Learning*, 2021.

<span id="ref-14"></span>\[14\] Chuan Guo, Geoff Pleiss, Yu Sun, and Kilian Q. Weinberger. On calibration of modern neural networks. In *International Conference on Machine Learning*, 2017.

<span id="ref-15"></span>\[15\] Yonatan Geifman and Ran El-Yaniv. Selective classification for deep neural networks. In *Advances in Neural Information Processing Systems*, 2017.

<span id="ref-16"></span>\[16\] Edward J. Hu, Yelong Shen, Phillip Wallis, et al. LoRA: Low-rank adaptation of large language models. In *International Conference on Learning Representations*, 2022.

<span id="ref-17"></span>\[17\] Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, and Luke Zettlemoyer. QLoRA: Efficient finetuning of quantized LLMs. In *Advances in Neural Information Processing Systems*, 2023.
