# MundiLoop v1: A Dual-Speed Robot-Use Agent for Gaze-Anchored Affective Interaction

**Mundiscope Research**

## Abstract

A robot responding to a speaker must preserve a spatial reference while moving, retain acoustic cues altered by normalization, and coordinate motion with variable planning time. We present MundiLoop v1, an embodied robot-use agent for non-prehensile interaction on a WidowX 250s. A wrist camera establishes a gaze reference. An edge process combines audiovisual expression probabilities, Chinese speech recognition, paralinguistic tags, and microphone levels measured before normalization. After perception returns, the controller dispatches an opening gesture while a language model plans its continuation. Both stages share five spatial controls and a tempo parameter. A separate controller evaluates distal link positions and schedules joint commands at 100 Hz. We evaluate the architecture with a recorded perception benchmark, controlled arbitration probes, deterministic kinematic replay, and photographs of seven hardware configurations. All 50 service requests passed response validation. Mean request time was 549.03 ms across the workload and 663.44 ms for audiovisual input. At a fixed gaze reference, six complete motion programs yielded 54,168 modeled point evaluations with maximum reach of 0.259 m and minimum height of 0.152 m. The experiments distinguish the perception delay preceding an opening from the planning interval that can overlap physical motion.

## 1. Introduction

A bow is a relative movement. A robot must first locate the speaker, then depart from that reference and recover it. If gaze stabilization remains active throughout the bow, it opposes the intended gesture. If the reference is discarded, a subsequent turn toward the speaker requires reacquisition. This coupling between perception and action motivates a posture representation anchored to the last visual observation.

A second coupling arises in time. A short expression may justify an immediate posture change while the appropriate continuation still depends on the words and conversational history. MundiLoop separates these decisions. The opening uses a deterministic mapping from turn evidence to beats. The continuation can revise the initial interpretation while the robot is moving. A local controller owns the geometric checks and the joint command schedule.

### Summary of contributions

- We combine a wrist-relative gaze reference with four sources of affective evidence, including acoustic levels retained before waveform normalization.
- We define a shared action interface for reactive and deliberative planning and derive its local inverse and trajectory continuity conditions.
- We separate service measurements, numerical motion replay, and hardware observations to evaluate the timing and geometry of a seven-expression repertoire.

![Figure 1](figures/fig1_mundiloop_rua_architecture.png)

**Figure 1.** The affective robot-use agent. Wrist sensing establishes a reference for expressive motion. The two planning stages share a posture interface, and the local controller feeds joint state and the changing wrist view back to the next turn.

## 2. Related Work

OpenVLA learns a mapping from visual observations and instructions to robot actions [[1](#ref-1)]. Robot-use agents instead give a reasoning model access to perception and control tools [[2](#ref-2)]. Robo-Harness K1 exposes geometric measurements [[3](#ref-3)], and Fast-RUA delegates spatial calculations to dedicated tools [[4](#ref-4)]. We use this separation for a task in which the principal output is the robot's own posture.

Prior work on expressive robots treats motion as a design variable in human interaction [[5](#ref-5)]. Image-based visual servoing regulates a feature in the camera plane [[6](#ref-6)]. Our controller alternates between regulating that feature and holding its reference fixed during a gesture. Runtime shielding separates proposed actions from admissibility checks [[7](#ref-7)]. We implement that separation with sampled forward kinematics on the robot.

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

MundiSense H3 supplies seven probabilities [[8](#ref-8)]. SenseVoiceSmall supplies a Chinese transcript and speech emotion recognition (SER) tags [[9](#ref-9)]. For original waveform RMS $a>10^{-4}$, the server scales samples by $0.055/a$ on edge requests and clips to $\pm0.99$. The microphone branch preserves both the mean and the maximum frame RMS.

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

System 0 subdivides each straight joint-space segment until the largest single-joint increment is at most 0.02 rad. For a homogeneous home point $p_j^0$ after $j$ joints, the space-frame screw representation [[10](#ref-10)] gives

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

## 7. Discussion and Limitations

The audiovisual request median of 650.55 ms already exceeds the 0.6 s response objective in the architecture diagram. The opening overlaps deliberation after the perception reply. The diagram's 30 Hz denotes camera acquisition. The sub-35 ms voice objective and actual command cadence require synchronized microphone, scheduler, and encoder timestamps. Two audio periods alone span 32 ms.

The inverse is local to unsaturated poses at a fixed anchor. Motion replay covers authored continuations and sampled points. The controller defaults to 0.38 rad/s, enforces a 0.80 rad/s request ceiling, and allows expressive tempos above the configured 0.45 rad/s normal setting. A $C^1$ join constrains velocity, while interruption can change acceleration abruptly. The configured 140 ms hover and 0.45 m separation differ from the duration rule and the demo's 0.38 m proximity default. The demo skips depth older than 350 ms. Cradle recovery permits boundary exceptions and a direct fallback. These paths merit instrumented tests before extending reach or adding contact.

The resolver can reconsider a rejected service result. Multi-party interaction requires speaker attribution and an explicit abstention policy at dispatch. Observer studies should test which gestures remain distinguishable across seating positions. Coordinated speech and object-assisted interaction add further timing and payload constraints.

## 8. Conclusion

A gaze-relative interface allows an authored opening and a generated continuation to share a motion controller. The separation also exposes where latency enters the loop. Faster planning can reduce gaps between acts, while faster perception is needed to advance the first motion. The replay establishes a reproducible reference for evaluating both changes against the same geometric constraints.

## References

<span id="ref-1"></span>\[1\] Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, et al. OpenVLA: An open-source vision-language-action model. *arXiv preprint arXiv:2406.09246*, 2024.

<span id="ref-2"></span>\[2\] Grid Robotics. Envisioning agentic robotics: A new era of robotic systems. *arXiv preprint arXiv:2611.18359v1*, 2026.

<span id="ref-3"></span>\[3\] Zexi Li, Yehang Zhang, Wenqian Li, et al. Robo-Harness K1: Harnessing robot-use agents via perception augmentation. *arXiv preprint arXiv:2609.29389v1*, 2026.

<span id="ref-4"></span>\[4\] RobotEra RUA Team. Fast-RUA: Post-training a real-time robot-use agent. *arXiv preprint arXiv:2612.06021v1*, 2026.

<span id="ref-5"></span>\[5\] Guy Hoffman and Wendy Ju. Designing robots with movement in mind. *Journal of Human-Robot Interaction*, 3(1):91–122, 2014.

<span id="ref-6"></span>\[6\] François Chaumette and Seth Hutchinson. Visual servo control. Part I: Basic approaches. *IEEE Robotics and Automation Magazine*, 13(4):82–90, 2006.

<span id="ref-7"></span>\[7\] Mohammed Alshiekh, Roderick Bloem, Rüdiger Ehlers, Bettina Könighofer, Scott Niekum, and Ufuk Topcu. Safe reinforcement learning via shielding. In *AAAI Conference on Artificial Intelligence*, 2018.

<span id="ref-8"></span>\[8\] Mundiscope Research. MundiSense v1: Selective audiovisual emotion recognition in Chinese dialogue. Technical report, Mundiscope Research, 2026.

<span id="ref-9"></span>\[9\] Keyu An, Qian Chen, Chong Deng, et al. FunAudioLLM: Voice understanding and generation foundation models for natural interaction between humans and LLMs. *arXiv preprint arXiv:2407.04051*, 2024.

<span id="ref-10"></span>\[10\] Kevin M. Lynch and Frank C. Park. *Modern Robotics: Mechanics, Planning, and Control*. Cambridge University Press, 2017.
