# EmpathAI: customer support that remembers the conversation

**Project overview · December 2026 · Local research prototype**

A customer says, “I already tried that. I’m frustrated. Can I talk to someone?” Three things need to happen. The service desk should remember the advice it gave, acknowledge the customer’s words, and bring a representative into the conversation with enough context to help.

EmpathAI brings those tasks together in a working English-language service desk. It accepts text, live speech and recordings, finds guidance in approved documents, shows its sources and lets a human take over the same case.

**The main finding:** the system can usefully adapt its response even when its emotion predictions are unreliable. It can act on what the customer explicitly says, track unresolved steps and make its advice traceable. Voice predictions need a much smaller role. In the full speech test, a simple guess of “neutral” would have beaten the model on accuracy.

[Watch the narrated walkthrough](demo/EmpathAI.mp4) · [Open the offline demo](demo/EmpathAI.html) · [Run the project](README.md) · [View the slides](demo/EmpathAI-slides.pdf) · [Read the technical report](REPORT.md)

## 1. What problem does it solve?

Support quality often breaks down between turns. A password reset instruction may be correct the first time. Repeating it after the customer reports that the email never arrived makes the interaction worse. An empathetic sentence alone cannot fix that.

| Where support can break down | What EmpathAI does | What the customer or agent can check |
|---|---|---|
| The assistant repeats advice. | Tracks the issue, guidance already given and reported outcomes. | Does the next reply address what failed? |
| A confident answer conflicts with policy. | Looks up approved material, checks the answer and displays a source. | Does the cited passage support the instruction? |
| The customer expresses frustration or confusion. | Can add a brief acknowledgment or explain one step at a time. | Does the response acknowledge the words while preserving the facts? |
| The assistant guesses how someone feels from their voice. | Limits when speech can influence the reply. | Can a voice prediction alone trigger an apology or transfer? |
| A handoff forces the customer to start over. | Passes the conversation, prior guidance, references and unresolved issue to the inbox. | Can the representative continue from the last useful step? |

The design separates three decisions: **what advice is supported, how to deliver it, and who should handle the next step.** A model’s guess about someone’s mood cannot determine refund eligibility, authorize a transaction or change a policy.

## 2. What was built?

| Component | What it lets you do |
|---|---|
| **Customer service desk** | Ask questions, upload audio or video, start a two-way call, interrupt playback, correct the topic, inspect a citation or request a representative. |
| **Agent inbox** | Review a simulated ticket, read the customer’s own words, inspect supporting evidence, take over, reply and close the case. |
| **Recording and transcript lab** | Inspect predictions by turn, compare text, voice and available facial cues, and review conversation links and possible context. |
| **Speech lab** | Record or upload a short English utterance. Compare the transcript, raw voice score, calibrated score, adjusted text cue and suggested opening. |
| **Terminal test bench** | Test recognition, microphone and camera access, text and voice conversations, playback and integration without opening the browser app. |
| **Evaluation and presentation materials** | Reproduce selected checks, inspect model comparisons and confusion matrices, or demonstrate saved examples without installing the models. |

The service uses a fictional knowledge base covering sign-in, invoices, payments, deliveries, returns, wrong orders and service information. It tracks the active topic across turns, retries a pending billing question after an unclear reply, records supplied order references and passes them into the handoff summary. It has no connection to a real customer account, bank, order system or contact center.

## 3. Follow one case from start to finish

| Turn | What happens | Why it matters |
|---|---|---|
| **Customer:** “I forgot my password.” | The assistant explains how to request a reset email and cites `service.json#signin/1`. | The customer can inspect the instruction in the source. |
| **Customer:** “I am frustrated and it still does not work.” | The reply can begin “I’m sorry this has been frustrating.” It then suggests checking spam and confirming the account email, citing `service.json#signin/2`. | The customer’s wording guides the acknowledgment. The previous step and article determine what to try next. |
| **Customer:** selects **Request a human**. | A simulated ticket enters the queue. The assistant pauses. | The explicit request is sufficient. No emotion threshold stands between the customer and a person. |
| **Representative:** opens **Conversation inbox**. | The representative can see the request, advice, sources and reported difficulty, then take over and reply. | The record distinguishes an instruction that was given from an action the customer confirmed completing. |

For a different outcome, try **“My payment was deducted, but my order still shows unpaid.”** The assistant can cite the payment and order guidance, ask about the bank entry and route a reported posted debit for review. It cannot verify the bank balance or promise a refund. For an unsupported question such as **“Can you repair my violin?”**, the expected behavior is to acknowledge the lack of reliable guidance and offer review.

## 4. How the architecture works

![A customer asks a question. The system reads the message, checks guidance, tone and history, then gives a sourced reply.](docs/architecture.png)

### What past research told us

Nine papers in `docs/literature/` motivate the design. They do not supply model weights; they explain why the system is organised this way.

| Source | Finding | What EmpathAI does about it |
|---|---|---|
| EmotionLines (Chen et al., 2018) | Emotions must be read across every utterance of a multi-party dialogue. | Keeps turn order, speaker and prior steps in a conversation graph and case memory. |
| MELD (Poria et al., 2019) | About 13,000 multimodal utterances; context and multiple modalities both help. | Uses MELD as the emotion benchmark and keeps the conversation history in the loop. |
| DialogueGCN (Ghosal et al., 2019) | A graph over speaker dependencies carries context better than sequential models. | Adds a GNN over dialogue turns for analysis. |
| CMU-MOSEI (Zadeh et al., 2018) | Language, voice and face interact; fusion is not additive. | Keeps fusion and graph predictions visible for review. |
| M3ED (Zhao et al., 2022) | Emotion depends on scene, topic and interlocutor. | Treats a single-turn label as weak evidence about a person. |
| Lian et al. (2023), survey | Text, speech and face are the core channels; fusion methods differ. | Gives speech and text different authority in the live policy and keeps face optional. |
| SemEval-2024 Task 3 (Wang et al., 2024) | Extracting emotion–cause pairs from conversation is a difficult shared task. | Never claims a cause; the graph reports links for a human to read. |
| MIPS at SemEval-2024 Task 3 (Cheng et al., 2024) | A strong multimodal system reached 0.3435 weighted F1, third place. | Keeps a human reviewer in control of interpretation and handoff. |
| Wang and Yang (2025) | Fine-tuned Wav2vec2.0 reached about 73–74% on IEMOCAP; speech-emotion data are small and complex. | Calibrates speech scores and treats them as a bounded, supplementary cue. |

The face study in section 6 follows the same survey: if face is a core modality, do pretrained or from-scratch backbones serve it better? ResNet18 reached 79.16% test accuracy when pretrained and 76.36% validation from scratch, while both VGG16 runs failed to train.

### A. Understand the request

Typed messages enter the support workflow directly. During a live call, Vosk displays provisional words. When available, a local Whisper model checks the completed utterance. Uploaded recordings use Whisper to produce timestamped text segments. The transcript matters twice: it supplies both the service request and the words used to assess tone. A transcription mistake can therefore affect both.

### B. Find the right guidance

The system searches before drafting a factual reply. This approach is called **retrieval-augmented generation (RAG)**. It combines three ways of finding support material:

- Keyword and FAQ rules recognize familiar requests and short follow-ups.
- MiniLM represents the meaning of a question numerically. FAISS finds passages with similar meaning.
- A Kùzu knowledge graph connects issues with procedures, policy conditions and escalation rules. These connections help when a question spans several documents, such as a payment recorded by a bank but missing from an order.

Approved documents supply the knowledge index. Private conversations stay outside that index. A separate **conversation graph** links turns by order, speaker and shared context for analysis. It helps a reviewer inspect what preceded a complaint. A connection between statements does not establish what caused someone’s feelings.

### C. Decide what to do and how to say it

LangGraph coordinates the steps in `empath/care.py`. The workflow reads the case history and chooses among answering, clarifying, explaining, offering review, transferring, relaying a message or closing a confirmed resolution. A local FLAN-T5 model can propose wording. Evidence checks and approved fallback passages constrain the answer. A separate check limits added tone phrases to approved wording.

The default live call waits up to **400 milliseconds** for the current speech-emotion result. This is the extra wait for that cue, not the total call latency. If the result is late, the reply uses the current transcript. The late prediction can still appear in the analysis history, but it cannot confirm a later utterance.

### D. Keep the case consistent

SQLite stores messages, references, outcomes and ticket state. Revision checks stop an outdated assistant update from overwriting a human takeover. The browser streams synthesized audio for spoken replies. The agent can review and respond through the same case.

## 5. What role does emotion play?

The project uses pretrained models for text (DistilRoBERTa), speech (SpeechBrain Wav2Vec2) and optional facial expressions (ViT). It also trained small models to combine the signals and examine conversation context. The operational response policy gives priority to explicit wording and text. More experimental predictions remain available for review.

| Situation | Response policy |
|---|---|
| The customer explicitly says “I’m frustrated.” | Acknowledge the wording even if the voice prediction is neutral or positive. |
| Text suggests a negative emotion and speech agrees. | Speech can strengthen the text cue. |
| Text suggests a negative emotion and speech is neutral, weak or late. | Keep the text-driven response. |
| Text suggests a negative emotion but speech confidently predicts joy. | Use a neutral opening unless explicit wording resolves the conflict. |
| Speech predicts anger while text is neutral. | Speech alone adds no apology and creates no ticket. |

Repeated negative turns with unresolved difficulty can bring forward an **offer** of human help when explicit negative wording or current text-and-speech agreement supports it. The customer must accept that offer. Direct requests, sensitive reports and requests for actions requiring authorization have separate routing rules. A customer can receive help without ever being classified as upset.

## 6. What did the model comparison teach us?

### The model with the most correct guesses missed every non-neutral example

The initial experiment used the first 16 dialogues in each MELD split: 168 training turns, 168 development turns and 138 test turns. The table compares the **same 135 test turns** with all three signals available. MELD contains acted television dialogue. **Accuracy** counts correct guesses. **Macro F1** gives equal weight to all seven emotions, balancing missed cases against false alarms for each class. Higher is better for both.

| Input or model | Accuracy | Macro F1 |
|---|---:|---:|
| Words alone | 44.4% | **0.309** |
| Voice alone | 34.8% | 0.160 |
| Face alone | 23.0% | 0.165 |
| Words, voice and face combined | **45.9%** | 0.090 |
| Combined signals plus conversation history | 40.0% | 0.133 |

The combined model predicted neutral **134 times**, although only **63** examples were neutral. It correctly classified 62 neutral examples and **zero of the 72 other examples**. The text model made 60 correct predictions overall, including **29 outside neutral**. Two extra correct guesses hid a large difference in what the models detected.

Adding conversation history helped identify anger in this pilot, but the resulting model predicted only anger and neutral. Additional training trials did not establish a general advantage for combining signals. The text checkpoint may also have seen MELD during its original training. These findings support a cautious starting point for this prototype. They do not establish a universal ranking of the models.

### What happened after fine-tuning?

On 2,610 MELD test turns, text accuracy rose from 47.89% to 61.23% in round 1. Giving rare emotions more weight in round 2 reduced accuracy to 57.85% while improving test macro-F1 from 0.405 to 0.419. **The UI uses round 1** because it led on validation macro-F1. On the 135-turn subset, its text, fusion and graph macro-F1 scores were 0.379, 0.284 and 0.297. Round 2 scored 0.395, 0.343 and 0.358 respectively. See the [experiment and limitations](docs/meld-refresh.md).

### A confident voice prediction can still be wrong

A separate benchmark ran the speech model on **2,610 test utterances across 280 dialogues**. Its four outputs are anger, joy, neutral and sadness. It cannot predict the other three MELD labels: fear, disgust and surprise. The smaller comparison above used a different sample, which explains why its speech accuracy differs.

| Full speech test | Result | Practical interpretation |
|---|---:|---|
| Accuracy | 42.6% | Always guessing neutral would score 48.1%. |
| Macro F1 | 0.210 | Performance across the seven emotions is weak. |
| Negative-emotion precision | 44.2% | Fewer than half the negative predictions matched a negative label. |
| Negative-emotion recall | 41.3% | The model missed more than half the negative examples. |
| Calibration error | 0.563 → 0.097 | After adjustment, confidence was closer to observed correctness on average. |

The calibration experiment used 1,108 available development recordings and fitted a temperature of 18.430 on supported labels. The adjustment softens extreme scores while preserving which class ranks first. **Accuracy stayed at 42.6%.** The original scores remain available for review.

There is a cost to caution. In a separate check on 138 cached test turns, the strict agreement rule flagged just **one of 34 negative examples**. That check excluded explicit wording. It gives too little evidence to claim a precision improvement and shows why a support team should never depend on emotion detection to find everyone who needs help.

### Does the backbone matter? A separate face study

A second notebook (`models/train.ipynb`) trains VGG16 and ResNet18 on a nine-class face dataset with 2,284 test images. It uses a different dataset and label set, so its numbers are reported separately and enter no EmpathAI metric.

| Model | Best validation accuracy |
|---|---:|
| ResNet18, ImageNet pretrained | **79.23%** (79.16% test) |
| ResNet18, from scratch | 76.36% |
| Simple CNN | 68.32% |
| VGG16, pretrained | 21.98% |
| VGG16, from scratch | 21.98% |

Both VGG16 variants peaked at epoch one and stopped after six epochs. Identical validation accuracy cannot establish whether they always predicted one class. Pretrained ResNet18 led by 2.87 validation points in this run. Only the best model was scored on the test split. See the [saved figures](docs/face-models/README.md).

### Did the support workflow work?

| Check | Observed result | What it establishes |
|---|---|---|
| Document retrieval | On ten authored test questions, hybrid search found 91.7% of relevant passages within its first three results, compared with 86.7% for vector search alone. | Following document relationships helped on this small set. This is a retrieval score, not answer accuracy. |
| Customer-care scenarios | All eight passed, including clarification, recovery, unsupported questions, human takeover and media processing. | The system followed the expected paths. Two cases reached confirmed self-service resolution; the other tests had different goals. |
| Escalation routing | Three expected escalations found, no false positives across 16 labeled turns. | The authored examples passed. Three positive cases are too few to estimate real-world reliability. |
| Live browser call | First audio arrived 0.84–1.70 seconds after final text over four synthetic turns with round 1. | The call supported interruption, topic correction and handoff. This excludes capture and end-of-speech detection. Concurrent benchmarks caused timeouts. |
| Transcription | Six normalized exact matches on six synthetic reference phrases in a terminal check. | The recognizer worked for those phrases and voice. Accuracy on a person’s microphone remains unmeasured. |

Speech recognition asks **“What words were said?”** Speech emotion recognition asks **“Which emotion label best fits the sound?”** A correct transcript can accompany an incorrect emotion label. Neither score alone tells us whether the customer’s problem was resolved.

## 7. Where could this help in industry?

The strongest initial use case is **agent assistance for repetitive, documented support work**. A team can inspect suggested guidance and summaries before giving automation more responsibility.

| Setting | Example application | What a pilot should measure |
|---|---|---|
| IT help desk or software support | Continue account recovery from the last failed step and pass the history to a technician. | Repeated instructions, repeat contacts and confirmed resolution. |
| Retail and e-commerce | Distinguish an invoice download from an incorrect amount; route disputed charges to billing. | Correct routing, unsupported promises and time spent clarifying the issue. |
| Telecom and subscription services | Guide a caller through approved troubleshooting and offer a representative after repeated difficulty. | Time to reach a person, abandonment and unnecessary transfers. |
| Financial support | Surface approved procedure and preserve the customer’s account of a disputed payment for authorized review. | Policy compliance, missed mandatory reviews and summary errors. |
| Contact-center training and quality review | Replay consented examples, inspect sources and identify where an answer repeated or lost context. | Reviewer agreement, factual errors and examples where the AI guessed the customer’s feelings incorrectly. |

These are proposed applications. The project has **not measured savings, customer satisfaction, retention or return on investment**. A shorter call is a poor outcome if the customer must call back. Pair operational measures such as handling time with resolution, repeat-contact and safety measures.

## 8. What can you see in the demo?

1. **Check the facts.** In the [customer app](http://127.0.0.1:8501), run the password example and expand **Source**. Compare the first and second instructions.
2. **Check the tone.** In the [speech lab](http://127.0.0.1:8502), analyze **Demo Duplicate Charge**. The synthetic sample produced a raw anger score near 100%, reduced to 52.4% after calibration. The text cue was neutral, so the lab suggested no extra opening.
3. **Check the transcript.** Play **Demo Password**. In the recorded run, Whisper heard “side into” instead of “sign in” but captured “I am frustrated.” The wording drove the acknowledgment. This illustrates how a useful cue and a transcription error can coexist.
4. **Check the handoff.** Request a human and open the inbox. Identify what the customer said, which steps were supplied and what still requires review.
5. **Try a controlled comparison.** Say “I can’t sign in” twice with different delivery. Compare the transcripts before comparing voice scores. If the words changed, the experiment changed two inputs.

The localhost links require running the programs on your computer. The [README](README.md) covers installation and startup. The [offline walkthrough](demo/EmpathAI.html) replays saved model results and six simulated policy cases; it never records your voice. The [speech lab guide](docs/speech-demo.md) covers fresh inference.

## 9. What would it take to use this responsibly?

The prototype uses English, a small fictional knowledge base and a single-machine queue. A noisy microphone, accent, sarcasm, negation or several speakers can change the result. A camera can capture the wrong face. A citation makes an answer easier to check, but the article itself can be outdated or irrelevant.

The browser call discards live audio and camera frames after processing. Transcripts, model results and case history can persist in a local, unencrypted SQLite database. The optional API mode can send recent messages and retrieved passages to a configured provider. The terminal test bench has separate opt-in recording controls. Use fictional or authorized test material.

**A sensible deployment sequence:**

1. **Start with a narrow task.** Choose a documented, reversible service such as account-recovery guidance. Assign an owner to review articles, resolve contradictions and approve updates.
2. **Evaluate quietly first.** With permission, compare proposed answers and handoffs with agent decisions without changing what customers receive. Include different accents, devices, noise levels, communication styles and accessibility needs.
3. **Separate the effects.** Compare the existing workflow, grounded support with memory, and the same system with optional voice cues. Measure whether speech adds value beyond text and memory. Allow customers to decline optional analysis and request a human directly.
4. **Add operational protections.** Require authenticated roles, encrypted storage and transport, audit logs, deletion rules, consent controls and authorized integrations. Keep inferred emotions out of eligibility, fraud, pricing and employee-performance decisions.
5. **Set release criteria in advance.** Review missed urgent cases, incorrect advice, unnecessary transfers, delay and differences across groups. Disable optional emotion features if they add harm or show no measurable benefit. Preserve a usable text and human-support path.

## 10. Where to inspect the work

| Question | Starting point |
|---|---|
| How do I run or present it? | [README](README.md), [presentation with notes](demo/EmpathAI.pptx), [terminal guide](docs/terminal-tests.md) |
| How are decisions made? | [Customer workflow](empath/care.py), [tone policy](empath/graphrag/tone.py), [handoff memory](empath/graphrag/memory.py) |
| How are voice and other signals processed? | [Live calls](empath/live_voice.py), [recognizers](empath/recognition.py), [multimodal analysis](empath/workflow.py) |
| What supports the model claims? | [Matched comparison](models/research/metrics.json), [speech benchmark](reports/emotion_eval.json), [calibration and reliability bins](models/research/speech_calibration.json) |
| What supports the service claims? | [Retrieval results](docs/graph-evaluation.json), [scenario checks](tests/run_scenarios.py), [live-call test](tests/test_live_voice.py), [technical report](REPORT.md) |

## Conclusion

EmpathAI demonstrates that a service desk can remember a failed step, find the next supported instruction, acknowledge what the customer says and give a representative enough context to continue. Those behaviors are visible in the demo and testable against the conversation and its sources.

The model comparison also exposes a failure that a single accuracy figure would hide: the highest-scoring combined model missed every non-neutral example in the matched pilot. Calibration made voice scores less overconfident, while the underlying classification errors remained. That result explains the product decision to give the customer’s words priority and keep voice analysis optional.

**The most useful next question for an industry pilot is whether customers get the right help with less repetition and fewer missed handoffs.** An emotion feature earns a place only if it improves that outcome while preserving customer choice, privacy and access to a person.
