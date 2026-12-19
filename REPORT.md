# EmpathAI implementation and evaluation

**Technical report · 18 December 2026 · Local research prototype**

## Outcome

The customer, assistant and human representative share a revisioned case. The assistant can answer from sample documentation, ask for clarification, remember a supplied reference, advance through troubleshooting, explain a previous step and stop when a representative takes over. For example, the spoken duplicate-charge test produced a transcription, retrieved the billing article, and returned an invoice-comparison step with its source. It did not decide whether the customer was eligible for a refund.

### Architecture

![Customer-care architecture](docs/architecture.png)

```mermaid
flowchart LR
    Customer[Customer chat / microphone / upload] --> Care[Customer LangGraph]
    Customer --> Media[Whisper and timestamped segments]
    Media --> Analyst[ViT / Wav2Vec2 / text encoders]
    Care --> Analyst
    Analyst --> Models[Fusion MLP and graph network]
    Models --> Evidence[Observable cues and ECF evidence ranker]
    Evidence --> Care
    Docs[Approved documents] --> Search[FAISS search and Kuzu graph traversal]
    Care <--> Search
    Care --> Generate[Local FLAN-T5 or configured API]
    Generate --> Check[Verify source and approved wording]
    Check --> Case[(SQLite case, messages, sources and ticket)]
    Case --> Customer
    Case <--> Desk[Agent inbox and takeover]
    Lab[Standalone review lab] --> Analyst
```

### Workflow

```mermaid
flowchart TD
    Start[Receive text or transcribe recording] --> Intent[Classify request]
    Intent --> Retrieve[Retrieve relevant article or abstain]
    Retrieve --> Memory[Read issue, prior steps, reference and failures]
    Memory --> Signals[Consult available modalities and graph context]
    Signals --> Decision{Choose action}
    Decision -->|Known issue| Answer[Generate next cited step]
    Decision -->|Unclear or unsupported| Clarify[Ask a question or offer review]
    Decision -->|Repeated failure| Offer[Offer handoff]
    Decision -->|Confirmed handoff or sensitive case| Ticket[Prepare simulated ticket and summary]
    Decision -->|Human owns case| Relay[Relay customer message only]
    Decision -->|Confirmed success| Close[Resolve conversation]
    Answer --> Verify[Verify passage against KB]
    Verify --> Commit[Atomic revision-checked update]
    Clarify --> Commit
    Offer --> Commit
    Ticket --> Commit
    Relay --> Commit
    Close --> Commit
```

The customer graph in `empath/care.py` receives a transcript, classifies the intent, retrieves evidence, updates session context and selects a response. MiniLM embeds queries and approved chunks. FAISS finds semantically similar passages, Kùzu traverses related procedures and policies, and lexical matching helps route scoped FAQs. The evidence graph contains approved material. The separate conversation graph connects speaker turns for analysis.

Local FLAN-T5 selects supported wording or proposes a draft for evidence checks. Unsupported drafts fall back to approved wording; unknown questions can trigger abstention. An optional configured API receives recent messages and passages. The verifier checks the factual body and approved opening separately. SQLite revision checks prevent stale updates from overwriting a human takeover.

### Voice and response policy

The browser sends 16 kHz mono audio in 20 ms frames. Vosk displays partial words; cached Whisper checks the final transcript. Uploaded recordings use Whisper segments. SpeechBrain predicts anger, joy, neutral or sadness. DistilRoBERTa scores the text. An optional camera frame supports facial analysis, with no speaker identity guarantee. Fusion and graph predictions remain visible for agent review.

Live replies wait up to 400 ms by default for the current voice prediction. This limit applies only to the optional cue. Late results remain in the analysis history. Explicit customer wording takes priority. A neutral or weak voice cue preserves the text decision; confident joy can suppress an inferred negative cue. Speech alone cannot add an apology. Repeated negative turns and unresolved difficulty can accelerate an offer if current wording is explicitly negative or calibrated speech agrees with negative text. Acceptance, a direct request or a separate policy trigger is required for ticket creation.

### Example: one issue across three interactions

1. “I forgot my password” retrieves `service.json#signin/1`. The customer sees the reset instruction and its source.
2. “I am frustrated and it still does not work” adds an approved acknowledgment and advances to `service.json#signin/2`. The source still controls the troubleshooting instruction.
3. “Request a human” queues a simulated ticket and pauses the assistant. A representative can review the evidence, take over and close the case.

## Related work and motivation

Nine papers on emotion in conversation are kept in `docs/literature/`. They motivate the design choices rather than supply transferable model weights.

| Source | Finding that shaped EmpathAI | Design response |
|---|---|---|
| Chen et al. (2018), EmotionLines | Emotion is labelled on every utterance of a multi-party dialogue, so context across turns matters. | The conversation graph links turns by order, speaker and shared context; the care workflow reads previous turns. |
| Zadeh et al. (2018), CMU-MOSEI | Language, acoustic and visual cues interact, and fusion is not simply additive. | Multimodal models (fusion MLP, graph network) stay available for review alongside the text and speech signals. |
| Poria et al. (2019), MELD | About 13,000 utterances across 1,433 dialogues; contextual and multimodal information both help. | MELD is the benchmark used for the emotion experiments in this report. |
| Ghosal et al. (2019), DialogueGCN | A graph over self- and inter-speaker dependencies propagates conversational context better than sequential recurrence. | A graph representation of dialogue informs the GNN experiment; it is not used to decide policy. |
| Zhao et al. (2022), M3ED | Emotion depends on dialogue scene, topic and interlocutor; 990 dialogues across 56 series. | Supports a cautious, context-dependent reading of emotion rather than a single-turn classifier. |
| Lian et al. (2023), survey | Speech, text and face are the three core multimodal emotion channels; fusion strategies have distinct strengths and weaknesses. | Face is one optional channel; speech and text are used with different authority in the live policy. |
| Wang et al. (2024), SemEval-2024 Task 3 | Extracting emotion-cause pairs from conversations is a shared task with 143 registrations and 216 submissions. | The system does not claim causal explanations; the graph reports links, not causes. |
| Cheng et al. (2024), MIPS at SemEval-2024 Task 3 | A strong multimodal system reached 0.3435 weighted F1 on multimodal emotion-cause pair extraction, placing third. | Performance on emotion-cause analysis remains limited; EmpathAI keeps a human reviewer in the loop. |
| Wang and Yang (2025), PLOS ONE | Fine-tuned Wav2vec2.0 with an NCDE classifier reached 73.37% weighted and 74.18% unweighted accuracy on IEMOCAP; speech-emotion datasets are small and complex. | SpeechBrain Wav2vec2 predictions are calibrated and treated as a bounded, supplementary cue, not a decision. |

The separate face study in `docs/face-models/` follows the same survey: face is a core modality, and the question is whether pretrained or from-scratch convolutional backbones serve it better. ResNet18 reached 79.16% test accuracy when pretrained and 76.36% validation from scratch, while both VGG16 runs failed to train. The literature sets the rules; the checks in this report test whether the rules hold.

### References

- Chen, S.-Y., Hsu, C.-C., Kuo, C.-C., Huang, T.-H., & Ku, L.-W. (2018). EmotionLines: An Emotion Corpus of Multi-Party Conversations. *Proceedings of LREC 2018*.
- Cheng, Z., Niu, F., Lin, Y., Cheng, Z.-Q., Zhang, B., & Peng, X. (2024). MIPS at SemEval-2024 Task 3: Multimodal Emotion-Cause Pair Extraction in Conversations with Multimodal Language Models. *Proceedings of SemEval-2024*, 667–674.
- Ghosal, D., Majumder, N., Poria, S., Chhaya, N., & Gelbukh, A. (2019). DialogueGCN: A Graph Convolutional Neural Network for Emotion Recognition in Conversation. *Proceedings of EMNLP-IJCNLP 2019*, 154–164.
- Lian, H., Lu, C., Li, S., Zhao, Y., Tang, C., & Zong, Y. (2023). A Survey of Deep Learning-Based Multimodal Emotion Recognition: Speech, Text, and Face. *Entropy*, 25(10), 1440.
- Poria, S., Hazarika, D., Majumder, N., Naik, G., Cambria, E., & Mihalcea, R. (2019). MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in Conversations. *Proceedings of ACL 2019*, 527–536.
- Wang, F., Ma, H., Yu, J., Xia, R., & Cambria, E. (2024). SemEval-2024 Task 3: Multimodal Emotion Cause Analysis in Conversations. *Proceedings of SemEval-2024*.
- Wang, N., & Yang, D. (2025). Speech emotion recognition using fine-tuned Wav2vec2.0 and neural controlled differential equations classifier. *PLOS ONE*, 20(2), e0318297.
- Zadeh, A., Liang, P. P., Vanbriesen, J., Poria, S., Tong, E., Cambria, E., Chen, M., & Morency, L.-P. (2018). Multimodal Language Analysis in the Wild: CMU-MOSEI Dataset and Interpretable Dynamic Fusion Graph. *Proceedings of ACL 2018*, 2236–2246.
- Zhao, J., Zhang, T., Hu, J., Liu, Y., Jin, Q., Wang, X., & Li, H. (2022). M3ED: Multi-modal Multi-scene Multi-label Emotional Dialogue Database. *Proceedings of ACL 2022*, 5699–5710.

## Speech calibration

The development annotations contained 1,109 turns; one recording was missing. The fit used only the four supported labels among the 1,108 available recordings. A temperature of 18.430 scales the four probabilities before the response policy reads them. Unsupported classes remain at zero. The development sweep selected a 0.55 threshold for negative voice evidence. The same threshold is used for a joy conflict as a design choice. Original predictions remain available for audit.

| MELD test measure | Raw | Calibrated |
|---|---:|---:|
| Expected calibration error, ten bins | .563 | .097 |
| Negative log likelihood, 2,211 supported turns | 10.166 | 1.205 |
| Seven-class accuracy, 2,610 turns | 42.6% | 42.6% |
| Macro F1 | .210 | .210 |
| Top-two accuracy | 64.1% | 64.1% |

Expected calibration error measures the average gap between confidence and observed correctness, weighted by bin size. The drop shows substantially better agreement in aggregate. The predicted class stayed unchanged. Always predicting neutral would reach 48.1% accuracy. Speech cannot predict fear, disgust or surprise and recalled only 13% of sadness examples.

Speech alone detected negative labels with .442 precision, .413 recall and .427 F1. A stricter text-plus-speech agreement proxy flagged just one of 34 negative examples across 138 cached turns. That sample cannot demonstrate a precision gain. It excludes explicit wording. These acted TV utterances do not measure real customer distress, microphone accuracy or transcription error.

Sources: `models/research/speech_calibration.json` and `reports/emotion_eval.json`. Reproduce with `python -m tests.calibrate_speech` and `python -m tests.evaluate_emotion` in separate runs using the local MELD splits.

## Model experiments

**Original pilot, preserved.** The first 16 complete dialogues in each official MELD split yielded 168 training, 168 development and 138 test utterances. These scores compare the **same 135** test utterances with all modalities available. Precision and recall are macro averages over seven fixed labels.

| Model | Accuracy | Precision | Recall | Macro-F1 |
|---|---:|---:|---:|---:|
| Face only | .230 | .181 | .248 | .165 |
| Speech only | .348 | .148 | .190 | .160 |
| Text only | .444 | .353 | .442 | **.309** |
| Learned fusion | .459 | .066 | .141 | .090 |
| Fusion + graph | .400 | .113 | .196 | .133 |

Graph context improved on the fusion pilot; text alone performed better on Macro-F1. High fusion accuracy alongside low Macro-F1 reflects poor minority-class results. `models/research/metrics.json` includes the label order, per-model coverage, all metrics and confusion matrices. The upstream text checkpoint used MELD, so independence from its pretraining/fine-tuning data is unverified.

**Additional sweep.** `models/care_sweep/metrics.json` records six validation trials per architecture: two learning rates (.001, .005) crossed with three profiles. Profiles vary hidden size (16/32/64), batch size (4/8/16), dropout (.1/.2/.3), optimiser (Adam/AdamW), weight decay (.001/.01/.03), maximum epochs (30/40/50), and early-stopping patience (4/6/8). Each run uses plateau-based learning-rate scheduling. Profile comparisons do not isolate the effect of individual settings. Each model's highest development Macro-F1 selected its checkpoint before test scoring.

Both winners used 64 hidden units, batch 16, AdamW, dropout .3, decay .03 and initial LR .001. Fusion selected epoch 6 (dev Macro-F1 .125); GNN selected epoch 4 (.137). Matched-test Macro-F1 was **.084 / .138** respectively. Full classification metrics and confusion matrices are in the sweep JSON. These are additional experiments on the same small pilot, not independent replication or a basis for replacing the default models.

**Text fine-tuning.** `models/tuned_text/trials.json` records the original three-epoch trials at two learning rates. Best development Macro-F1: **.3406** for the frozen encoder / trained head (LR .00005, epoch 3), **.3423** for training the head and last encoder block (same LR, epoch 1). The full MELD experiment below supersedes these pilot runs.

**Cause ranking.** The ECF 2.0 logistic ranker scored .708 average precision across 8,798 candidate test pairs, conditioned on annotated non-neutral targets and a bounded context window. This is evidence-ranking performance on dialogue data, not a validated causal inference or support-escalation metric.

**Separate face study (VGG16 vs ResNet18).** `models/train.ipynb` compares five classifiers on a separate nine-class face dataset with 2,284 test images. Pretrained ResNet18 reached .7923 validation and .7916 test accuracy; the custom version reached .7636 validation. A simple CNN reached .6832. Both VGG16 variants peaked at .2198 in epoch one and stopped after six epochs. The logs cannot establish why they stalled. Only the best model was evaluated on the test split. Its per-class counts support 1,808 correct predictions; a conflicting saved classification report shows .77. See `docs/face-models/`.

## Full MELD text fine-tuning

We trained on 9,989 utterances, selected checkpoints on 1,109 development utterances and evaluated on 2,610 test utterances. Round 1 updated the classifier and last transformer block. Round 2 continued from round 1 with two trainable blocks, half the learning rate and more weight on rare emotions.

| Text model | Development macro-F1 | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|
| Original | .347 | 47.89% | .355 |
| Round 1 | **.407** | **61.23%** | .405 |
| Round 2 | .400 | 57.85% | **.419** |

Round 1 won on development macro-F1. Round 2 identified 14 of 50 fear examples compared with 5 in round 1, but identified 131 fewer neutral examples. We inspected round 1 test errors before designing round 2, so the comparison is exploratory.

We also retrained the small fusion and graph models on 168 turns with inverse-frequency class weights. We reused face and voice features, updated text features, and selected checkpoints on 168 development turns. The following test scores use the same 135 fully observed turns as the original pilot.

| Macro-F1 | Original pilot | Retrained, original text | Round 1 text | Round 2 text |
|---|---:|---:|---:|---:|
| Text alone | .309 | .309 | .379 | .395 |
| Fusion | .090 | .272 | .284 | .343 |
| Graph | .133 | .247 | .297 | .358 |

The retraining settings alone improved the downstream models. Words alone still led in both rounds. The round 1 experiment is preserved in `models/meld_ui`. Both original and updated configurations passed the eight scripted scenarios with matching recorded results. See `docs/meld-refresh.md` for the protocol and metrics. The subsequent `models/meld_av` release reuses the round 1 text layers and replaces the media heads, calibration, fusion and graph weights. Its separate pilot results are in `docs/meld-av.md`.

## Customer-care evaluation

Four development queries selected a graph depth of two. On ten separate authored questions, hybrid retrieval achieved .917 recall at three and .950 mean reciprocal rank. Vector search scored .867 and .800; graph traversal alone scored .567 and .383. Hybrid search still led after the additional issue policies enlarged the graph. Recall measures the fraction of relevant passages found; reciprocal rank rewards an early correct result. On the authored policy and procedure files, typed extraction scored 1.00 precision and recall for 20 canonical entities and 21 domain assertions, including escalation links for delivery, sign-in, duplicate-charge, return and wrong-order issues. See `docs/graph-evaluation.json`. These ten queries are distinct from the routing check below.

`tests/run_scenarios.py` executes the real local pipeline, validates expected actions and source-step identifiers, and writes `outputs/care_evaluation.json` only after its assertions pass. The benchmark is a small, authored acceptance set. It was used during development, not held out for independent evaluation.

| Scenario | Observed outcome |
|---|---|
| FAQ | Retrieved hours, cited the policy, closed on customer confirmation. |
| Sign-in problem | Supplied three distinct, ordered recovery steps; closed on confirmation. |
| Ambiguous problem | Asked for clarification, then retrieved invoice guidance. |
| Unresolved billing complaint | Recalled the invoice reference, offered handoff, created one ticket on acceptance; human replied and closed. A stale takeover was rejected. |
| Unsupported query | Abstained, offered review, and supplied no invented source. |
| Sensitive charge report | Created a simulated human-review ticket without taking payment action. |
| Spoken duplicate-charge complaint | Transcribed the synthetic recording, used speech and text without face, retrieved the duplicate-charge article. |
| Video | Existing clip produced timestamped face, voice and text predictions plus fusion and graph outputs. No support outcome inferred from the clip. |

- **Retrieval:** 10/10 query labels correct, including three expected abstentions.
- **Response correctness and grounding:** 8/8 checked factual responses contained the expected cited step and matched its source passage. Each used local FLAN-T5. This checks factual grounding against the sample KB, not independent human satisfaction.
- **Escalation routing:** 3/3 labelled positive turns detected, no false positives across 16 labelled turns (precision 1.0, recall 1.0). Here “positive” means repeated-failure escalation or ticket creation, not merely mentioning human review in an unknown-answer fallback.
- **Task completion:** all eight scenario assertions passed; two self-service scenarios explicitly reached customer-confirmed resolution. Other expected outcomes were clarification, handoff, abstention or successful media analysis, not independent resolutions.
- **Interface:** `python -m unittest tests.test_interface` passed using a real audio upload through Streamlit, human-request button, takeover, bidirectional messaging, completed queue and a new empty session. Missing API credentials were separately checked to return the source-backed fallback. No paid live API was exercised.

## Limitations and future work

**Live voice extension.** `tests/test_live_voice.py` passed two four-turn customer calls through Chrome and the running Streamlit app. Inputs were generated on demand into a virtual microphone; no transcript injection or audio upload was used. The first call verified a cited sign-in answer, interrupted playback, a follow-up, correction to delivery, and authorization handoff. The second verified a reconnected call, two distinct billing steps, repeated failure and spoken acceptance of handoff. The test checked nonempty partial transcripts, receipt of synthesized audio packets, cancellation of scheduled playback, case persistence, camera/mic release and asynchronous speech, face, fusion and GNN outputs. The negative permission path kept text chat enabled.

All 51 tests pass with the round 1 integration, including the original-model fallback, resolution-wording, opening-phrasing and conversation-context checks. In the Chrome regression, final transcript to first synthesized audio packet took **1.70, 1.11, 1.00 and 0.84 seconds**. This excludes speech capture, the end-of-turn pause and device playback. Concurrent benchmarks previously caused test timeouts on the same machine. Run the checks separately. Physical microphones, acoustic echo and noisy-room intelligibility still need human testing. Live ASR targets English; speech synthesis uses macOS speech or eSpeak NG.

The knowledge base includes eight fictional FAQ articles and approved procedure, policy and dialogue documents. Matching and dialogue controls can miss paraphrases or misinterpret negation. The agent cannot access order records or perform financial actions. Speech segments may mix speakers. Intent predictions, changes in emotion and candidate explanations require human interpretation.

IEMOCAP evaluation is **pending licensed dataset access**. Real customer-support validation is future work. Priorities are a held-out support corpus with independent escalation and relevance labels, human grading of troubleshooting usefulness, uncertainty calibration, and substantially larger dialogue-level experiments. Before deployment, replace the demo password/session boundary with per-user identity and audited roles, define retention and deletion, encrypt case data, and integrate an authorised human support platform. The SQLite queue and five-minute media limit are intended for single-machine demonstrations.
