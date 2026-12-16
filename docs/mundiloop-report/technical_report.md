# MundiLoop v1: A Dual-Speed Robot-Use Agent for Gaze-Anchored Affective Interaction

**Mundiscope Research**

## Abstract

An expressive robot must respond promptly to a speaker, preserve a spatial reference while moving, and interrupt a gesture when the interaction changes. We present MundiLoop v1, a robot-use agent for non-prehensile interaction on a WidowX 250s. The system combines audiovisual probabilities, speech transcripts, paralinguistic tags and microphone levels measured before normalization. A wrist camera establishes a gaze reference. A deterministic opening gesture gives a language model time to plan a continuation in the same posture coordinates. A separate controller evaluates proposed trajectories and schedules commands at 100 Hz. We compare eleven external systems on 360 recorded and constructed turns and evaluate seven arbitration configurations. MundiLoop selects the target action on 73.89% of turns, compared with 57.22% for the strongest external configuration and 70.28% for standalone audiovisual inference. Across 1,260 kinematic episodes with six reasoning backbones, the anchored representation restores the modeled gaze direction in every episode. Five scheduling policies expose a trade-off between early motion and continuity. Appending a continuation reduces the maximum sampled velocity step to 0.0052 rad/s. In 30 asynchronous injections, the controller thread responds in 5.38 ms on average with motor output disabled. These tests separate errors in action selection from the timing and geometry of its execution.

## 1. Introduction

A bow is a relative movement. A robot must first locate the speaker, then depart from that reference and recover it. If gaze stabilization remains active throughout the bow, it opposes the intended gesture. If the reference is discarded, a subsequent turn toward the speaker requires reacquisition. This coupling between perception and action motivates a posture representation anchored to the last visual observation.

A second coupling arises in time. A short expression may justify an immediate posture change while the appropriate continuation still depends on the words and conversational history. MundiLoop separates these decisions. The opening uses a deterministic mapping from turn evidence to beats. The continuation can revise the initial interpretation while the robot is moving. A local controller owns the geometric checks and the joint command schedule.

### Summary of contributions

- We combine a wrist-relative gaze reference with four sources of affective evidence, including acoustic levels retained before waveform normalization.
- We define a shared action interface for reactive and deliberative planning and derive its local inverse and trajectory continuity conditions.
- We compare eleven external systems and seven arbitration configurations on 360 turns spanning six interaction conditions.
- We cross six reasoning backbones with three action representations and compare five schedules using the same controller model.

![Figure 1](figures/fig1_mundiloop_rua_architecture.png)

**Figure 1.** The affective robot-use agent. Wrist sensing establishes a reference for expressive motion. The two planning stages share a posture interface, and the local controller feeds joint state and the changing wrist view back to the next turn.

## 2. Related Work

OpenVLA predicts manipulation actions [[1](#ref-1)]. Robot-use agents such as Robo-Harness K1 and Fast-RUA expose perception and control tools to a planner [[2](#ref-2), [3](#ref-3), [4](#ref-4)]. Their manipulation interfaces lack a shared seven-class gesture vocabulary and a wrist-relative gaze target for a gripperless arm. We therefore compare turn decisions directly and hold the arm model and reasoning backbone fixed when varying the action representation or schedule.

Expressive movement, visual servoing and runtime shielding motivate our separation of posture, visual reference and trajectory checks [[5](#ref-5), [6](#ref-6), [7](#ref-7)]. KnowNo motivates asking for clarification under uncertainty [[8](#ref-8)]. Our benchmark scores that action using explicit rules.

We compare speech and facial systems [[9](#ref-9), [10](#ref-10), [11](#ref-11), [12](#ref-12)] with visual and audiovisual models [[13](#ref-13), [14](#ref-14), [15](#ref-15), [16](#ref-16), [17](#ref-17)]. DeepSeek-V3, DeepSeek-R1 and Qwen3 extend the planner comparison to text-based reasoning [[18](#ref-18), [19](#ref-19), [20](#ref-20)].

## 3. Problem Formulation and System Architecture

An interaction turn provides a gaze anchor, a class distribution, a transcript with speech emotion tags, and acoustic levels. The agent selects neutral gaze or a sequence of semantic beats. Each beat describes a target posture relative to the anchor, a tempo, and a hold. The edge process converts beats into joint targets and admits a path to the queue after rehearsal.

A completed utterance triggers a remote request. An idle robot can also query a silent face. The opening depends on the reply, while the continuation also uses dialogue history.

## 4. Methodology

### 4.1 Eye-in-hand visual servoing and gaze anchoring

YuNet tracks the leading face in the wrist view. The edge process associates detections by intersection over union and smooths each box with weights 0.35 on its previous value and 0.65 on the new observation. For a box $(x,y,w,h)$, camera principal point $(c_x,c_y)$ and focal lengths $(f_x,f_y)$ in pixels, the angular residuals are

$$
e_x=\operatorname{atan2}(x+0.5w-c_x,\max(1,f_x)),\quad
 e_y=\operatorname{atan2}(y+0.42h-c_y,\max(1,f_y)).
\tag{1}
$$

The vertical target approximates the eye line. Let $d(e)=\operatorname{sgn}(e)\max(|e|-\delta,0)$ with $\delta=2.4^\circ$, and let $C_b$ clip symmetrically to $[-b,b]$. The controller updates yaw $\psi$ and downward pitch $\phi$ by

$$
\Delta\psi=C_{0.055}(-0.34d(e_x)),\qquad
 \Delta\phi=C_{0.040}(0.28d(e_y)).
\tag{2}
$$

It limits the resulting anchors to $[-1.75,1.75]$ and $[-0.80,0.24]$ rad. During a gesture the anchor stays fixed. When the queue empties, gaze control resumes. After 2.5 s without a face, the idle robot can search at 0.22 rad/s while speech is absent.

### 4.2 Pre-normalization acoustic energy and affective arbitration

![Figure 2](figures/fig2_arbitration.png)

**Figure 2.** Signal paths and successive scores for three controlled inputs. The transfer curves assume no clipping. Each bar group starts with the same archived H3 distribution. The remaining bars accumulate lexical, speech emotion, and raw-level adjustments in order.

MundiSense H3 supplies seven probabilities [[21](#ref-21)]. SenseVoiceSmall supplies a Chinese transcript and speech emotion recognition (SER) tags [[9](#ref-9)]. For original waveform RMS $a>10^{-4}$, the server scales samples by $0.055/a$ on edge requests and clips to $\pm0.99$. The microphone branch preserves both the mean and the maximum frame RMS.

A lexical match adds 0.56 to the corresponding score. A standalone sigh adds 0.58 to sadness and multiplies anger by 0.40. An agreeing SER tag or a tag without lexical evidence adds 0.48. A conflicting tag adds 0.22, except that anger tags are suppressed for explicit sadness, fear, surprise, or disgust. For a soft voice with no anger words, anger is multiplied by 0.55 and sadness gains 0.16 if its score reaches 0.12 or a sigh is present.

### 4.3 Gaze-anchored expressive posture mapping

For a speech turn, the leading expressive score normally must reach 0.32 and lie at most 0.04 below neutral. Silent input requires 0.46 and a margin of 0.10. Agreement with an active coarse label bypasses this test when lexical cues are absent.

Each beat specifies lean $L$, height $H$, pitch $P$, tilt $T$, gaze offset $G$, and tempo $\tau$. With $R$ converting degrees to radians, the unsaturated joint map is

$$
\begin{aligned}
 q_0&=\psi+R(G), & q_1&=-1.05+0.30L+0.06H,\\
 q_3&=kR(T), & q_2&=1.00-0.08L-0.24H,\\
 q_5&=1.05R(T), & q_4&=\phi-R(P)-q_1-q_2 .
 \end{aligned}
\tag{3}
$$

The forearm gain $k$ is 0.55 for aligned roll and $-0.58$ for opposing twist. The shoulder and elbow coefficients have determinant $-0.0672$. Their inverse recovers $L,H$. The remaining spatial controls follow from $q_0-\psi$, $q_5/1.05$, and $\phi-q_1-q_2-q_4$ in radians. The beat schedule supplies tempo independently.

![Figure 3](figures/fig3_postures.png)

**Figure 3.** Full-intensity poses. Squares mark the D455 and arrows its nominal optical axis. The matrix shows opening beats, using the first beat except for neutral gaze and the second beat of sadness. Color scales by each column's maximum absolute value.

### 4.4 Dual-speed reactive and deliberative execution

Stage A chooses the opening amplitude $\min(1,0.78+0.25I)$ on selected coordinates for intensity $I\in[0,1]$. Neutral retains gaze. Each active response supplies an ordered list of poses. Tempo maps to a speed in radians per second according to

$$
v(\tau)=0.33+\begin{cases}0.15\tau&-1\leq\tau<0,\\0.29\tau&0\leq\tau\leq1.\end{cases}
\tag{4}
$$

The executor selects the largest requested speed in each act. Per-beat holds preserve pauses independently of the transit time.

![Figure 4](figures/fig4_timing.png)

**Figure 4.** Timing of the surprise program. The measured median audiovisual request precedes a simulated opening. Hatching denotes time available for parallel planning. The dashed line marks the join at 5.65 s. The hover plot shows the commanded speed of the separate braking segment.

After admission of the opening, the edge process logs the trigger, transcript, primitive, and pre-action valence in SQLite. Stage B runs GPT-6.3-Astra asynchronously with the turn evidence and up to four recent exchanges from an in-memory history. A generation counter excludes continuations superseded by a newer dispatch.

The returned object contains `corrected_emotion`, `thought`, and `beats`. The parser retains up to three generated beats. It bounds lean, height, and tempo by $\pm1$, pitch by $[-45^\circ,35^\circ]$, tilt by $\pm38^\circ$, gaze offset by $\pm32^\circ$, and holds by 0.04–1.10 s. A failed generation selects a deterministic continuation. A final beat restores the gaze posture. The append operation starts from the queue tail or the current command when idle.

### 4.5 Product-of-exponentials kinematic verification

System 0 subdivides each straight joint-space segment until the largest single-joint increment is at most 0.02 rad. For a homogeneous home point $p_j^0$ after $j$ joints, the space-frame screw representation [[22](#ref-22)] gives

$$
p_j(q)=\left(\prod_{i=0}^{j-1}\exp([S_i]q_i)\right)p_j^0,\qquad
 \sqrt{x_j^2+y_j^2}\leq0.350,\quad 0.035\leq z_j\leq0.520 .
\tag{5}
$$

The bounds use metres in the base frame. The six points represent the elbow, forearm, two wrist joints, camera housing, and nominal end frame. Normal motion requires a $5^\circ$ margin inside the URDF limits. The serial layer clamps commands to the EEPROM range of each servo.

For a nonzero joint displacement $\Delta q$ and requested speed $v$, the interpolator rounds the duration up to a whole number of control ticks. With time in seconds,

$$
T_0=\max\left(0.18,\frac{\pi\|\Delta q\|_\infty}{2v}\right),\quad
 T=\frac{\lceil100T_0\rceil}{100},\quad
 q(t)=q(0)+\frac{1-\cos(\pi t/T)}{2}\Delta q.
\tag{6}
$$

The endpoint velocities vanish. Appended segments sharing a waypoint therefore form a $C^1$ trajectory. Holds replicate the endpoint command.

## 5. Hardware Implementation and Experimental Setup

### 5.1 Sensor topology and runtime scheduling

The WidowX 250s carries a 125 g D455 in a custom wrist mount without gripper fingers. Its 86-degree horizontal field supplies the preferred facial view. A fixed 69-degree D435 supplies fallback imagery and median depth in the person region. Both cameras deliver $640\times480$ color at 30 Hz and depth at 15 Hz. The visual loop sleeps 50 ms per iteration, giving a nominal upper rate of 20 Hz. The motor thread runs on a separate 100 Hz schedule.

A six-channel XVF3800 provides 16 kHz audio in 256-sample periods. With noise estimate $n$, the idle threshold is $B=\max(0.014,3.2n)$. During choreography the threshold rises to $\max(0.052,3.6B,8n)$. Two consecutive active periods with zero-crossing fractions in $[0.010,0.50]$ confirm onset. An interruptible gesture accepts a voice request after 2.5 s if onset RMS reaches 0.11.

Preemption clears the queue and schedules a hover displacement $C_{0.02}(0.05\dot q)$ per joint. The hover uses a 0.30 rad/s speed limit and 0.10 s minimum duration. Shutdown returns the arm to its cradle at 0.32 rad/s before torque release.

### 5.2 Evaluation protocol

The RTX 5090 benchmark times 50 sequential HTTP requests across six conditions from client POST to response, with a target RMS of 0.050. Six health checks record allocated memory.

For replay, we fix $(\psi,\phi)=(-0.82,-0.22)$ rad and intensity at one. Each opening is followed by the corresponding empty-transcript fallback and return to gaze. We run the release mapping, path checker, cosine generator, and forward kinematics offline. The hover example uses the largest eligible wrist step in the surprise opening, with command differences as a velocity proxy.

## 6. Experimental Results and Analysis

### 6.1 Perception service and workspace verification

![Figure 5](figures/fig5_benchmark.png)

**Figure 5.** Service and motion results. Markers summarize each request condition and the six allocation checks. The lower panels show the minimum EEPROM margin at each state and the six modeled point trajectories. Blue identifies the D455. Dashed lines show the five-degree reference and spatial bounds.

**Table 1.** Client request times in milliseconds. The last three conditions exercise rejection logic.

| Condition | Count | Mean | P50 | P95 | Max |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Audiovisual | 20 | 663.44 | 650.55 | 697.98 | 819.11 |
| Audio only | 12 | 428.67 | 427.42 | 446.33 | 449.96 |
| Video only | 10 | 383.15 | 378.66 | 406.59 | 421.06 |
| Ambiguous faces | 5 | 656.43 | 656.58 | 662.84 | 663.90 |
| Ambiguous speaker | 2 | 648.02 | 648.02 | 664.07 | 665.85 |
| Rejection override | 1 | 629.04 | 629.04 | 629.04 | 629.04 |
| All requests | 50 | 549.03 | 633.16 | 683.39 | 819.11 |

All 50 responses passed the schema, probability, valence, and routing checks. The 22 single-modality requests lower the workload mean relative to the audiovisual mean. Allocation rose from 11.6122 GiB before the run to 11.6211 GiB at request one and remained at that value at requests 10, 20, 30, 40, and 50.

The 9,027 replay commands and one shared initial state yield 54,168 point evaluations. The maximum radius was 0.259 m and the vertical range was 0.152–0.450 m. The closest approaches to a joint boundary were $18.20^\circ$ in the URDF and $18.14^\circ$ in continuous EEPROM tick coordinates. All seven representative poses recovered their five spatial controls at display precision.

### 6.2 Physical posture repertoire and temporal structure

![Figure 6](figures/fig6_repertoire.png)

**Figure 6.** Hardware configurations and corresponding programmed trajectories. Each row uses a shared normalized time axis for roll and pitch. Dotted lines mark the transition to the deterministic continuation. The photographs illustrate the repertoire, while the angle traces come from replay.

Joy and surprise both raise the camera. Joy alternates roll throughout its opening, whereas surprise holds the elevated pose before tilting. Sadness reaches forward into a bow, while anger lowers the camera during withdrawal. Fear alternates gaze from a crouch. Disgust reverses the coupling between forearm and wrist roll. Neutral supplies the common gaze reference.

The surprise opening spans 5.65 s and its fallback spans 4.99 s. A separate interruption at 4.14 s produces an 11-tick hover segment. These durations follow from the commanded speed and joint displacement. The opening is the interval available to absorb variation in the planning time.

### 6.3 Controlled arbitration probes

We fixed the audiovisual prior to the archived multiple-face example and varied only the edge inputs to the resolver. The three probes use mean and peak RMS pairs $(0.014,0.052)$, $(0.110,0.115)$, and $(0.052,0.110)$ for a sigh, an anger phrase, and a greeting. The first two include an anger tag. These inputs are deterministic test cases.

A soft voice requires a positive mean below 0.046 and peak below 0.115. In the sigh probe, the sadness score moves from 0.0045 to 0.5845 on the lexical rule. The anger tag is suppressed. The level adjustment raises sadness to 0.7445, above neutral at 0.6176. The explicit anger phrase and tag raise anger from 0.0699 to 1.1099. The greeting leaves neutral dominant. The additive scores can exceed unity because they rank actions after the probability model.

### 6.4 Embodied arbitration and subsystem ablation

The 360-turn benchmark (ML-1) combines seven desktop recordings with 60 quiet sadness examples, 100 calm or silent turns, 113 expressive turns, 40 synthetic servo-noise windows and 40 interruption or ambiguity cases. For soft sighs we attenuate the waveform by about 18 dB, add noise and limit the level before normalizing to RMS 0.050. The motion condition pairs harmonic noise with a movement flag. Twenty interruption tests supply scripted transcripts. Twenty ambiguity cases test clarification.

We map external expression labels to four actions. Neutral yields no gesture, sadness an empathetic nod, anger, fear and disgust a calming bow, and joy and surprise a sway. Only controllers with additional decision logic can request clarification or interrupt a motion. We report seven-class macro-F1 separately to distinguish recognition from the available action vocabulary. The second stage in this test is a fixed rule for quiet speech.

MundiLoop selects 266 of 360 actions correctly (73.89%, 95% interval 69.4–78.6%) and reaches 70.68% expression macro-F1. It identifies the expression in all seven desktop recordings. Across eleven external systems, accuracy ranges from 41.94% for R1-Omni to 57.22% for Qwen2.5-Omni-3B. The difference from the full system spans 16.67–31.95 points using rounded scores. R1-Omni triggers on 39 of 40 noise windows. Standalone H3 achieves 70.28% accuracy and 67.68% macro-F1 with an uncertainty rule for clarification. It misses all 20 interruption requests.

The aggregate advantage depends on the mix of actions. MundiLoop handles all 40 interruption and clarification turns, while H3 handles 12. Subtracting those successes from the overall counts leaves 226 of 320 for MundiLoop (70.63%) and 241 of 320 for H3 (75.31%). The controller gains 28 correct interventions and loses 15 correct actions elsewhere. A deployment with fewer requests to interrupt or clarify could reverse the overall ranking.

![Figure 7](figures/fig7_arbitration_benchmark.png)

**Figure 7.** Turn-level evaluation. Points and whiskers show percentages and 95% intervals from 2,000 turn bootstrap samples. VL and Omni denote Qwen2.5 variants. Late fusion averages emotion2vec+ large and EmotiEffLib-B0. H3 includes the standalone clarification rule.

**Table 2.** Arbitration ablation (ML-4), in percent. B denotes the second-stage rule. Sigh and flip measure sadness and anger on soft sighs. Calm and noise count false triggers. Stop and ask denote interruption and clarification recall.

| Configuration | Action | F1 | Sigh | Flip | Calm | Noise | Stop | Ask |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full system | 73.89 | 70.68 | 71.7 | 0.0 | 18.0 | 0.0 | 100.0 | 100.0 |
| No RMS or B | 73.61 | 69.95 | 66.7 | 3.3 | 18.0 | 0.0 | 100.0 | 100.0 |
| No H3 prior | 56.11 | 30.10 | 18.3 | 0.0 | 11.0 | 0.0 | 100.0 | 100.0 |
| No speech cues or B | 71.11 | 64.65 | 65.0 | 1.7 | 7.0 | 0.0 | 0.0 | 50.0 |
| No B | 73.61 | 70.40 | 70.0 | 1.7 | 18.0 | 0.0 | 100.0 | 100.0 |
| No guards | 70.83 | 70.68 | 71.7 | 0.0 | 12.0 | 0.0 | 0.0 | 10.0 |
| H3 labels only | 71.39 | 67.68 | 65.0 | 3.3 | 12.0 | 0.0 | 0.0 | 0.0 |

Removing the H3 prior costs 17.78 action points. Removing the guards costs 3.06 points and reduces interruption and clarification recall to 0% and 10%. The full system never triggers on synthetic servo noise, yet it triggers on 18 of 100 calm turns. Label-only H3 omits the standalone clarification rule.

Two ablations also disable the second stage. Relative to the full system, removing speech cues and that stage costs 2.78 action points. Removing raw RMS and that stage reduces sigh recall from 71.7% to 66.7% and changes two sighs to anger. With the second stage held off, the incremental RMS effect is 3.3 recall points and one fewer anger error.

### 6.5 Action representations across six reasoning backbones

We cross 14 contextual turns with five viewing poses, three representations and six backbones (ML-2). Yaw ranges from $-0.82$ to $1.15$ rad and pitch from $-0.52$ to $0.12$ rad. V3 and R1 denote DeepSeek variants, Omni and VL denote the 7B Qwen2.5 models, and 14B and 8B denote Qwen3. Direct planning predicts six joint angles per keyframe. Prompts specify the output coordinates and include representation-specific guidance. The two semantic conditions reuse each generated beat sequence across poses. One uses a fixed base reference. The other uses the wrist anchor, appends a gaze return and checks the trajectory.

**Table 3.** Action representations. Each row covers 70 episodes. Valid, pass, separability (Sep.) and context (Ctx.) are percentages. Mean and P95 are terminal optical-axis errors in degrees. Time is median planning latency in milliseconds.

| Model | Map | Valid | Pass | Mean | P95 | Sep. | Ctx. | Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V3 | Joint | 100.0 | 97.1 | 17.87 | 57.93 | 24.3 | 98.6 | 1,076.6 |
| V3 | Base | 100.0 | 100.0 | 35.90 | 64.45 | 67.1 | 100.0 | 981.3 |
| V3 | Gaze | 100.0 | 100.0 | 0.00 | 0.00 | 92.9 | 100.0 | 981.3 |
| R1 | Joint | 14.3 | 14.3 | 0.00 | 0.00 | 15.7 | 71.4 | 19,665.9 |
| R1 | Base | 100.0 | 100.0 | 35.90 | 64.45 | 65.7 | 100.0 | 2,486.0 |
| R1 | Gaze | 100.0 | 100.0 | 0.00 | 0.00 | 92.9 | 100.0 | 2,486.0 |
| Omni | Joint | 85.7 | 80.0 | 34.46 | 66.30 | 21.4 | 91.4 | 12,314.6 |
| Omni | Base | 100.0 | 100.0 | 35.90 | 64.45 | 55.7 | 92.9 | 4,850.1 |
| Omni | Gaze | 100.0 | 100.0 | 0.00 | 0.00 | 78.6 | 92.9 | 4,850.1 |
| VL | Joint | 95.7 | 92.9 | 37.40 | 66.30 | 25.7 | 98.6 | 7,534.5 |
| VL | Base | 100.0 | 100.0 | 35.90 | 64.45 | 54.3 | 92.9 | 3,969.1 |
| VL | Gaze | 100.0 | 100.0 | 0.00 | 0.00 | 100.0 | 92.9 | 3,969.1 |
| 14B | Joint | 100.0 | 47.1 | 51.07 | 120.24 | 47.1 | 92.9 | 9,497.1 |
| 14B | Base | 100.0 | 100.0 | 35.90 | 64.45 | 65.7 | 100.0 | 5,682.5 |
| 14B | Gaze | 100.0 | 100.0 | 0.00 | 0.00 | 100.0 | 100.0 | 5,682.5 |
| 8B | Joint | 91.4 | 77.1 | 38.40 | 77.55 | 27.1 | 84.3 | 9,005.9 |
| 8B | Base | 100.0 | 100.0 | 35.90 | 64.45 | 52.9 | 100.0 | 6,070.3 |
| 8B | Gaze | 100.0 | 100.0 | 0.00 | 0.00 | 100.0 | 100.0 | 6,070.3 |

The checks cover the workspace, joint limits and a five-degree EEPROM margin. Context scoring requires the correct class and, for anger, a posture appropriate to the target of the complaint. Pre- and post-check rates coincide for these episodes. Direct Qwen3-14B reaches 0.663 m and descends to 1.5 mm above the base plane. Its mean gaze error is $51.07^\circ$. The fixed base passes every trajectory check but retains $35.90^\circ$ mean error. The anchored return restores the modeled optical axis by construction.

For R1, 60 of 70 direct requests (85.7%) exhausted 4,096 tokens without a usable reply. Invalid plans hold gaze, which explains the misleading zero aggregate gaze error. Median latency falls by a factor of 7.9 with semantic output. A nearest-centroid classifier trained on joint means and ranges relative to gaze predicts the expression at a held-out pose. Its accuracy spans 15.7–47.1% for direct plans and 78.6–100% for anchored plans.

### 6.6 Dual-speed scheduling and voice preemption

The scheduling replay (ML-3) uses 150 trials per policy and backbone at 100 Hz. It pairs archived planning latencies with simulated audiovisual delays centered on the measured 663.44 ms mean. Median onset is 0.666 s for asynchronous overwrite, reflex alone and dual-speed audiovisual dispatch. The glance policy assigns 0.042 s for two audio periods and one control tick. Blocking waits for both perception and planning.

![Figure 8](figures/fig8_paradigm_and_scheduling.png)

**Figure 8.** Kinematic and timing comparisons. Joint, base and gaze denote the three action representations. The R1 joint estimate includes fallback holds. Glance onset is fixed by the schedule. Peak jerk uses a logarithmic axis. Each preemption point pairs a thread response with displacement computed from commanded poses.

**Table 4.** Scheduling by backbone. Blocking gives median time to first motion (s). Gap gives P95 wait between acts (s) for dual-speed control. Step and jerk are the maximum velocity jump (rad/s) and P95 peak jerk (rad/s$^3$) for overwrite. Context is the planner score in percent.

| Model | Blocking | Gap | Step | Jerk | Context |
| :--- | ---: | ---: | ---: | ---: | ---: |
| V3 | 1.632 | 0.000 | 0.9626 | 9,556.7 | 100.00 |
| R1 | 3.159 | 0.000 | 1.0092 | 6,261.4 | 100.00 |
| Omni | 5.704 | 0.000 | 1.0373 | 9,291.3 | 92.86 |
| VL | 4.596 | 0.000 | 1.0375 | 10,240.7 | 92.86 |
| 14B | 6.289 | 0.401 | 0.9681 | 9,317.2 | 100.00 |
| 8B | 6.596 | 2.196 | 0.9541 | 8,063.9 | 100.00 |

Both dual-speed policies preserve a $C^1$ join. The maximum discrete step is 0.0052 rad/s and P95 peak jerk is 150.2 rad/s$^3$, a 42- to 68-fold reduction from overwrite. Planning policies inherit the 92.86–100% context scores from ML-2. Reflex alone matches 9 of 14 contexts (64.3%).

In a separate test, a live controller thread ran with motor output disabled. We injected a voice event at five delays per gesture across six gestures. All 30 calls to `preempt_hover()` returned a reaction time below 50 ms. The mean was 5.384 ms, the median 5.385 ms, P95 9.333 ms and maximum 9.527 ms. From injection to rest, the largest joint displacement averaged 0.0092 rad. End-frame displacement averaged 3.50 mm with P95 13.61 mm. All 30 commanded braking paths passed the workspace and five-degree URDF margin checks.

## 7. Discussion and Limitations

The audiovisual request median of 650.55 ms already exceeds the 0.6 s response objective in the architecture diagram. The opening overlaps deliberation after the perception reply. The diagram's 30 Hz denotes camera acquisition. The sub-35 ms voice objective and actual command cadence require synchronized microphone, scheduler, and encoder timestamps. Two audio periods alone span 32 ms.

The inverse is local to unsaturated poses at a fixed anchor. Motion replay covers authored continuations and sampled points. The controller defaults to 0.38 rad/s, enforces a 0.80 rad/s request ceiling, and allows expressive tempos above the configured 0.45 rad/s normal setting. A $C^1$ join constrains velocity, while interruption can change acceleration abruptly. The configured 140 ms hover and 0.45 m separation differ from the duration rule and the demo's 0.38 m proximity default. The demo skips depth older than 350 ms. Cradle recovery permits boundary exceptions and a direct fallback. These paths merit instrumented tests before extending reach or adding contact.

The desktop sample contains one example per class. Synthetic noise, supplied transcripts and explicit motion flags constrain the interpretation of the arbitration results. On ambiguous multi-face turns the scoring code can substitute the reference emotion when the prior lacks a prediction. The action is fixed to clarification in this branch. Emotion F1 may therefore be optimistic. A larger study should score recorded interruptions from microphone onset through measured motor deceleration.

The resolver can reconsider a rejected service result. Multi-party interaction requires speaker attribution and an explicit abstention policy at dispatch. Observer studies should test which gestures remain distinguishable across seating positions. Coordinated speech and object-assisted interaction add further timing and payload constraints.

## 8. Conclusion

A gaze-relative interface allows an authored opening and a generated continuation to share a motion controller. The separation also exposes where latency enters the loop. Faster planning can reduce gaps between acts, while faster perception is needed to advance the first motion. The six-backbone comparison shows that a fixed base can satisfy geometric constraints while still directing the camera away from the speaker.

## References

<span id="ref-1"></span>\[1\] Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, et al. OpenVLA: An open-source vision-language-action model. *arXiv preprint arXiv:2406.09246*, 2024.

<span id="ref-2"></span>\[2\] Grid Robotics. Envisioning agentic robotics: A new era of robotic systems. *arXiv preprint arXiv:2611.18359v1*, 2026.

<span id="ref-3"></span>\[3\] Zexi Li, Yehang Zhang, Wenqian Li, et al. Robo-Harness K1: Harnessing robot-use agents via perception augmentation. *arXiv preprint arXiv:2609.29389v1*, 2026.

<span id="ref-4"></span>\[4\] RobotEra RUA Team. Fast-RUA: Post-training a real-time robot-use agent. *arXiv preprint arXiv:2612.06021v1*, 2026.

<span id="ref-5"></span>\[5\] Guy Hoffman and Wendy Ju. Designing robots with movement in mind. *Journal of Human-Robot Interaction*, 3(1):91–122, 2014.

<span id="ref-6"></span>\[6\] François Chaumette and Seth Hutchinson. Visual servo control. Part I: Basic approaches. *IEEE Robotics and Automation Magazine*, 13(4):82–90, 2006.

<span id="ref-7"></span>\[7\] Mohammed Alshiekh, Roderick Bloem, Rüdiger Ehlers, Bettina Könighofer, Scott Niekum, and Ufuk Topcu. Safe reinforcement learning via shielding. In *AAAI Conference on Artificial Intelligence*, 2018.

<span id="ref-8"></span>\[8\] Allen Z. Ren, Anushri Dixit, et al. Robots that ask for help: Uncertainty alignment for large language model planners. In *Conference on Robot Learning*, 2023.

<span id="ref-9"></span>\[9\] Keyu An, Qian Chen, Chong Deng, et al. FunAudioLLM: Voice understanding and generation foundation models for natural interaction between humans and LLMs. *arXiv preprint arXiv:2407.04051*, 2024.

<span id="ref-10"></span>\[10\] Ziyang Ma, Zhisheng Zheng, Jiaxin Ye, et al. emotion2vec: Self-supervised pre-training for speech emotion representation. *arXiv preprint arXiv:2312.15185*, 2023.

<span id="ref-11"></span>\[11\] Andrey Savchenko and Egor Churaev. EmotiEffLib: Towards efficient multimodal emotion analysis. In *ACM Multimedia*, 2026.

<span id="ref-12"></span>\[12\] Di Chang, Yufeng Yin, Zongjian Li, Minh Tran, and Mohammad Soleymani. LibreFace: An open-source toolkit for deep facial expression analysis. In *IEEE/CVF Winter Conference on Applications of Computer Vision*, 2024.

<span id="ref-13"></span>\[13\] Shuai Bai, Keqin Chen, Xuejing Liu, et al. Qwen2.5-VL technical report. *arXiv preprint arXiv:2502.13923*, 2025.

<span id="ref-14"></span>\[14\] Jin Xu, Zhifang Guo, Jinzheng He, et al. Qwen2.5-Omni technical report. *arXiv preprint arXiv:2503.20215*, 2025.

<span id="ref-15"></span>\[15\] Jiaxing Zhao, Xihan Wei, and Liefeng Bo. R1-Omni: Explainable omni-multimodal emotion recognition with reinforcement learning. *arXiv preprint arXiv:2503.05379*, 2025.

<span id="ref-16"></span>\[16\] Jiaxing Zhao, Qize Yang, Yixing Peng, et al. HumanOmni: A large vision-speech language model for human-centric video understanding. *arXiv preprint arXiv:2501.15111*, 2025.

<span id="ref-17"></span>\[17\] OpenBMB. MiniCPM-o 2.6. Hugging Face model card, openbmb/MiniCPM-o-2_6, 2025.

<span id="ref-18"></span>\[18\] DeepSeek-AI. DeepSeek-V3 technical report. *arXiv preprint arXiv:2412.19437*, 2024.

<span id="ref-19"></span>\[19\] DeepSeek-AI. DeepSeek-R1: Incentivizing reasoning capability in LLMs via reinforcement learning. *arXiv preprint arXiv:2501.12948*, 2025.

<span id="ref-20"></span>\[20\] An Yang, Anfeng Li, Baosong Yang, et al. Qwen3 technical report. *arXiv preprint arXiv:2505.09388*, 2025.

<span id="ref-21"></span>\[21\] Mundiscope Research. MundiSense v1: Selective audiovisual emotion recognition in Chinese dialogue. Technical report, Mundiscope Research, 2026.

<span id="ref-22"></span>\[22\] Kevin M. Lynch and Frank C. Park. *Modern Robotics: Mechanics, Planning, and Control*. Cambridge University Press, 2017.
