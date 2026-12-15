# MundiSense v1: Selective Audiovisual Emotion Recognition in Chinese Dialogue

**Mundiscope Research**

## Abstract

An audiovisual emotion recognizer deployed on continuous dialogue must select a modality route, decide when evidence supports a label, and determine which speech interval the label describes. We present MundiSense v1, a seven-class system for Chinese dialogue that combines an adapted multimodal language model with two temporal specialists. A log-linear decision layer fuses class probabilities and separates the neutral operating point from the confidence threshold for abstention. We examine these decisions through speaker-disjoint development, a held-out test of 1,929 EmotionTalk utterances, a cross-corpus sentiment test, and a continuous replay. With reference clips, the system obtains a macro-F1 of 0.6451. The selective operating point retains 88.49% of inputs and scores 0.6418 when rejections count as missed labels. On a dialogue-timed stream, replacing reference boundaries with voice activity detection reduces macro-F1 from 0.6487 to 0.6240. Sadness exhibits the largest class-specific decline. A fixed valence projection achieves a Pearson correlation of 0.7923 on 976 available CH-SIMS v2 clips. During a three-hour stress replay, the 95th percentile of input lag is 1.00 s, whereas utterance completion reaches 11.02 s at the same percentile. These results distinguish the effects of evidence selection, speech segmentation, and scheduling on the reliability of a turn-level prediction.

## 1. Introduction

A brief negative response can occur between two neutral turns. A detector that merges the three intervals presents a classifier with a different task from the one defined by the annotation. A detector that splits the response can separate facial movement from the stressed syllable. Both errors persist even when the classifier processes every incoming frame on time.

MundiSense treats the input interval and the decision to emit a label as explicit parts of audiovisual inference. A general multimodal model captures joint evidence from speech and face motion. Specialist encoders retain separate estimates for each signal. Their common output space permits a direct comparison between adding an expert, changing the neutral decision threshold, and withholding an uncertain response.

We study Chinese dialogue because EmotionTalk supplies utterance-level multimodal expression labels [[1](#ref-1)], while CH-SIMS v2 provides a separate test of signed sentiment [[2](#ref-2)]. We quantify how much sentiment information a fixed projection of the seven expression probabilities retains.

### Summary of contributions

- We construct a modality-adaptive ensemble with a shared probability interface and separate operating rules for label selection and abstention.
- We isolate the effects of expert composition, selective prediction, and automatic segmentation through matched comparisons.
- We evaluate a frozen sentiment projection across corpora and decompose streaming delay into input lag, post-endpoint processing, and utterance completion.

## 2. Related Work

Multimodal emotion recognition draws on lexical, prosodic, and facial signals at different time scales. EmotionTalk assigns a joint label to each utterance. CH-SIMS v2 annotates sentiment, including cases in which verbal and visual evidence differ [[1](#ref-1), [2](#ref-2)]. These targets motivate separate categorical and continuous evaluations.

Qwen2.5-Omni provides a common model for audiovisual inputs [[3](#ref-3)]. R1-Omni studies explainable emotion recognition with reinforcement learning [[4](#ref-4)]. Our use of a multimodal model centers on its class distribution. We combine this distribution with predictions from HuBERT speech features [[5](#ref-5)] and CLIP visual features [[6](#ref-6)]. The specialist heads pool evidence over time while retaining the original feature encoders.

Confidence calibration concerns the relationship between predicted probability and empirical correctness [[7](#ref-7)]. Selective classification trades coverage for lower risk on accepted inputs [[8](#ref-8)]. In our setting, a decision bias can change the selected class. We therefore evaluate the probability of the selected label and report both accepted coverage and missed labels over the full cohort.

## 3. Problem Formulation and System Architecture

For a target interval, let $A$ denote mono speech, $V$ a tracked sequence of face crops, and $\mathcal{C}$ the set of neutral, joy, sadness, anger, fear, disgust, and surprise. The system returns a distribution $p$ over $\mathcal{C}$, the active route, and a decision in $\mathcal{C}\cup\{\bot\}$, where $\bot$ denotes abstention. The annotation target is the multimodal expression assigned to the interval.

![Figure 1](figures/fig1_architecture.png)

**Figure 1.** Full-input and fallback inference. Each expert returns seven probabilities. The available signals select one of three fitted fusion rules. A neutral offset determines the candidate label before the confidence gate selects an output.

The audiovisual route H3 uses one audiovisual query and two specialists. The speech route $H_A$ evaluates an audio query and A3. The visual route $H_V$ combines a visual query, V2, and the auxiliary facial expert V1. The system abstains when both inputs are absent or when the second track score reaches half the leading score. This last rule isolates ambiguity about the target from uncertainty about its expression.

## 4. Methodology

### 4.1 Parameter-efficient adaptation and temporal pooling

We adapt Qwen2.5-Omni-7B with low-rank updates to the language attention and visual blocks [[9](#ref-9), [10](#ref-10)]. The base uses NF4 double quantization with BF16 computation. We freeze the audio tower. Training alternates audiovisual, audio-only, and silent visual examples so the same adapter, $Q_{\mathrm{mix}}$, can serve all three routes.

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

## 7. Discussion and Limitations

The architecture comparison covers 15 development speakers and the final expression test covers four. Speaker resampling preserves repeated observations within a speaker, but uncertainty about new recording environments remains substantial. FMH contributes to checkpoint selection and calibration. Its scores characterize development choices. The earlier comparison of recipes used CH-SIMS validation, and validation and test share some source videos. The transfer experiment measures a fixed decision rule on held-out clips.

The stream construction excludes competing voices. A second face is a cue to ambiguity, while speaker attribution requires an audiovisual association test. A natural recording study should vary microphone distance, overlapping speech, and off-axis views, with errors reported separately for attribution and expression.

The replay met the backlog criterion and missed the original wall-time, scheduled-latency, and memory-growth thresholds. A practical next experiment would compare incremental outputs against the final segment decision. Measuring the frequency and duration of subsequent revisions would quantify the latency cost of waiting for a stable label.

## 8. Conclusion

H3 retains most of the development performance of a five-component ensemble while using one multimodal query. The stream experiments identify two separate costs of merging. It alters the evidence used for recognition and delays completion of earlier turns. Evaluating both effects gives a more informative account of interaction latency than inference time alone.

## References

<span id="ref-1"></span>\[1\] Haoqin Sun, Xuechen Wang, Jinghua Zhao, et al. EmotionTalk: An interactive Chinese multimodal emotion dataset with rich annotations. *arXiv preprint arXiv:2505.23018*, 2025.

<span id="ref-2"></span>\[2\] Y. Liu et al. Make acoustic and visual cues matter: CH-SIMS v2.0 dataset and AV-Mixup consistent module. In *International Conference on Multimodal Interaction*, 2022.

<span id="ref-3"></span>\[3\] Jin Xu, Zhifang Guo, Jinzheng He, et al. Qwen2.5-Omni technical report. *arXiv preprint arXiv:2503.20215*, 2025.

<span id="ref-4"></span>\[4\] Jiaxing Zhao, Xihan Wei, and Liefeng Bo. R1-Omni: Explainable omni-multimodal emotion recognition with reinforcement learning. *arXiv preprint arXiv:2503.05379*, 2025.

<span id="ref-5"></span>\[5\] Wei-Ning Hsu, Benjamin Bolte, Yao-Hung Hubert Tsai, Kushal Lakhotia, Ruslan Salakhutdinov, and Abdelrahman Mohamed. HuBERT: Self-supervised speech representation learning by masked prediction of hidden units. *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, 29:3451–3460, 2021.

<span id="ref-6"></span>\[6\] Alec Radford, Jong Wook Kim, Chris Hallacy, et al. Learning transferable visual models from natural language supervision. In *International Conference on Machine Learning*, 2021.

<span id="ref-7"></span>\[7\] Chuan Guo, Geoff Pleiss, Yu Sun, and Kilian Q. Weinberger. On calibration of modern neural networks. In *International Conference on Machine Learning*, 2017.

<span id="ref-8"></span>\[8\] Yonatan Geifman and Ran El-Yaniv. Selective classification for deep neural networks. In *Advances in Neural Information Processing Systems*, 2017.

<span id="ref-9"></span>\[9\] Edward J. Hu, Yelong Shen, Phillip Wallis, et al. LoRA: Low-rank adaptation of large language models. In *International Conference on Learning Representations*, 2022.

<span id="ref-10"></span>\[10\] Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, and Luke Zettlemoyer. QLoRA: Efficient finetuning of quantized LLMs. In *Advances in Neural Information Processing Systems*, 2023.
