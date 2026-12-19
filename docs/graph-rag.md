# Graph-RAG implementation record

## 1 · Inspection and design

Python 3.11.18 on arm64; existing PyTorch/Transformers/SpeechBrain, LangGraph, Streamlit, pandas, PyArrow, Datasets and Hub are usable. `empath/recognition.py` exposes `Recognizers.face(path,start,end)`, `face_frame(frame)` and `speech(waveform)`; these return MELD-aligned probability lists or `None`. Standalone CSVs use `timestamp,emotion,confidence` or `start_time,end_time,emotion,confidence`. Preserve the ViT and Wav2Vec2 weights and implementation. `empath/workflow.py` already computes modality predictions and conversational GNN features. `empath/live_voice.py` already has bounded asynchronous enrichment.

`empath/care.py` runs LangGraph; `empath/replies.py` constrains generation; `cases.py` persists session state and tickets. `views/customer.py`, `views/agent.py` and the voice transport consume `Care.respond`. Preserve the stable `knowledge/service.json` references. `empath/knowledge.py` is a lexical FAQ router, **not** a knowledge graph. MELD, ECF and tuned model artifacts are research inputs and will not enter the knowledge index.

Build a separate approved document corpus, persisted normalized sentence embeddings with FAISS, an embedded Kùzu property graph, provenance checks and a hybrid evidence selector. Reuse existing verified reply and handoff paths. Keep customer messages outside the knowledge store. Baseline: `HF_HUB_OFFLINE=1 python -m tests.run_scenarios` passed eight scenarios before integration.

## Reproduction

From the repository root, activate `venv` and install `requirements.txt`. The first build needs the embedding model cache or Hub access. With the weights cached, all indexing, retrieval and evaluation can run with `HF_HUB_OFFLINE=1`.

```sh
python -m empath.graphrag.engine
python -m tests.evaluate_graph
python -m tests.run_scenarios
python -m unittest tests.test_graph_documents tests.test_interface tests.test_live_voice
streamlit run app.py --server.address 127.0.0.1
```

`EMPATH_EMBEDDER` defaults to `sentence-transformers/all-MiniLM-L6-v2`; `EMPATH_INDEX` defaults to `outputs/graph-rag`. `EMPATH_KB` selects the source directory. The FAISS worker is a separate process because importing both FAISS's and PyTorch's OpenMP runtimes caused an abort on this Mac. No duplicate-runtime override is needed.

## 2 · Source permissions and ingestion

`python scripts/dataset_inventory.py` writes [source metadata](dataset-registry.json), including per-configuration schemas, split counts, licence declarations, gating, file listings and revisions where available. These are publisher declarations, not permission to republish. No third-party corpus was installed. Bitext, Full-Ecom, FAQ, CLINC, MultiWOZ and Taskmaster are conversation/intent research candidates. The multi-domain match is tentative and lacks verified licensing; the ticket listing is noncommercial and Vartalaap is gated. CFPB counts and terms were not independently verified (API timed out). None supplies authoritative service policy. Approved acquisition, if separately authorized, retains raw files, metadata, and the selected original split outside the KB. No model training occurred.

`documents.ingest_documents()` reads local allowlisted files plus the trusted root FAQ arrays. `process_documents()` retains section boundaries, ordered steps and document metadata. The corpus includes eight demo articles and seven approved documents (35 chunks total), including the issue-resolution policies and dialogue documents. Only text-layer PDFs are supported; PDF reading order and complex table layouts need human review. Unknown effective dates remain null.

## 3–5 · Embeddings, graph and retrieval

`vectors.generate_embeddings()` caches vectors by text, encoder and revision; `engine.update_knowledge_graph()` publishes a new immutable snapshot after both stores finish. A changed snapshot rebuilds the graph and FAISS structure, but only embeds uncached texts. Old snapshots remain on disk. First-vector self-search produced cosine ≈1.00. Corpus updates require a fresh `GraphKnowledge` instance.

`graph.build_knowledge_graph()` stores typed nodes and directed facts with chunk references and supporting text. The extractor recognizes curated terminology, affirmative controlled-language sentences and the structured FAQ's step sequence. Arbitrary prose remains retrievable but is not guaranteed to produce a relationship. `GraphKnowledge.retrieve_vector_context`, `retrieve_graph_context` and `hybrid_retrieve` are read-only; no generated database queries are executed. Hybrid ranking sums cosine, hop-weighted evidence and the scoped FAQ signal. For the disputed payment, two hops reach `Payment discrepancy → payment review policy → refund decisions`, alongside the order policy and investigation steps.

## 6–8 · Answers, cues and handoff

`billing-intake.md` holds customer-facing guidance and `invoice-help.md` distinguishes a copy/download request from an incorrect invoice. The catalog's `answers` map attaches sample utterances to `ANSWER_LEADS_TO` edges; `conditions` supplies the competing meanings when polarity matters. A session remembers the source of the previous question. For an answer to that question, `DialogueIndex` traverses its outgoing Kùzu edges and compares the utterance with reachable answers using sentence embeddings or DeBERTa entailment. Exact short answers remain deterministic. A specific correction can supersede an exhausted FAQ answer, while direct copy/download requests remain FAQ actions and bare yes/no replies do not jump to another entry question. The graph also records `Incorrect invoice` as a `CustomerIssue` with policy and billing-review escalation edges. Local FLAN-T5 receives conversation history, the selected passages and relevant edges. Open drafts must retain the evidence and its qualifications; unsupported drafts fall back to constrained generation or the passage. The graph contains curated guidance, not learned transaction data. Handoff and resolution remain explicit application actions.

`empath/care.py` routes finalized voice transcripts and chat through the same graph. On the payment example it requests the bank entry status, advises comparing the receipt, and cites both the no-repeat-payment instruction and the refund decision boundary. A reported posted debit after clarification triggers a simulated human ticket. There is no bank lookup. A repeated payment phrase (“payment issue payment issue”) does not advance the branch by keyword alone: it asks the focused charge-versus-failed-payment question, and a second repeat offers a human rather than looping. `evidence.verify_response()` checks approved answer variants and source passages; `memory.manage_conversation()` and `prepare_handoff()` store case-local entities, questions, sources, outcomes and a recommended next step. The customer view exposes citations; the agent desk shows evidence paths and the ticket. The recorded step history means guidance was supplied, not proof that the customer completed it.

`graphrag/tone.py` selects approved openings separately from the verified factual body. Explicit wording takes priority. Negative text can receive an acknowledgment without audio. Neutral, uncertain or missing speech leaves the text cue intact. A confident joy prediction suppresses a negative text prediction. Negative speech can reinforce negative text; it cannot initiate styling. Face and fused scores remain available for review. Earlier offers require repeated negative turns, unresolved difficulty, and either explicit negative wording or current negative text with speech agreement. Customers must accept; emotion never creates a ticket.

Live calls warm the model during the greeting and wait up to 400 ms for current speech (`EMPATH_SPEECH_CUE_WAIT`, range 250–500 ms, `0` for background only). The worker reuses the result. Late speech remains in case analysis and cannot validate a different turn. Demo mode skips emotion models by default; `EMPATH_EMOTION=on` enables text emotion there, and `off` disables response styling.

Live face/speech enrichment uses the existing bounded background worker. The read-only `emotion_signals()` adapter attaches available model labels, scores and timestamps to the agent handoff; missing cues are allowed. Previously uploaded recordings retain the existing synchronous analysis path. No checkpoint changes were made. `tests.run_scenarios` passed all eight original scenarios after integration. On the restarted server at `http://127.0.0.1:8501`, the invoice sequence “This is about a invoice.” → “I have got the wrong invoice.” → “I have got a wrong invoice.” → “The amount is wrong.” returned the clarification, the mismatch question, cited general review and cited amount review in order; “yes” queued a demo ticket. A fresh conversation with “I need an invoice PDF” still returned the download step. On the same server, “I forgot my password” followed by “I am frustrated and it still does not work” returned the cited sign-in recovery step with the approved frustration opener, preserving the source and action. Earlier payment and voice integration checks also passed for the shared voice/text workflow.

## 9 · Held-out comparison

Four authored validation queries selected hop depth (MRR .875 at both 1 and 2; the specified tie-break prefers 2). Ten separate authored test queries were never indexed. [Per-query ranks and scores](graph-evaluation.json) are reproducible with `python -m tests.evaluate_graph`.

| Retrieval | Precision@3 | Recall@3 | MRR |
|---|---:|---:|---:|
| Vector | .333 | .867 | .800 |
| Graph | .267 | .567 | .383 |
| Hybrid | .367 | .917 | .950 |

## 10 · Emotion model evaluation

`python -m tests.evaluate_emotion` runs real SpeechBrain inference on all 2,610 MELD test utterances (280 dialogues, all media present) and also reports the precomputed 16-dialogue ablation subset and bundled demo audio. Full output is in `reports/emotion_eval.json`.

| Signal | Count | Accuracy | Macro F1 | Notes |
|---|---:|---:|---:|---|
| Speech (fresh MELD test) | 2,610 | .426 | .210 | Top-2 accuracy .641; performance on the 16-dialogue subset alone was .355/.161, showing sample variance |
| Text (cached test subset) | 138 | .442 | .306 | Pretrained text checkpoint used MELD; possible training overlap |
| Face (cached test subset) | 135 | .230 | .165 | Largest detected face only |
| Fusion (cached test subset) | 138 | .464 | .091 | Trained on only 16 dialogues (168 turns) |
| GNN (cached test subset) | 138 | .406 | .134 | Trained on only 16 dialogues (168 turns) |

Speech per-class F1 on the full test split: neutral .590, anger .382, joy .325, sadness .175, and 0.000 for disgust, fear and surprise. The SpeechBrain checkpoint has four IEMOCAP outputs (anger, joy, neutral, sadness), so the three unsupported MELD labels can never be predicted by speech; even on supported classes, sadness recall was .130. Binary negative-emotion detection (anger/disgust/fear/sadness vs the rest) gave precision .442, recall .413, F1 .427 against a .257 base rate; always answering "not negative" would score .743 accuracy, above the model's .715. Mean maximum softmax confidence was .99, so the raw scores are strongly overconfident and low-confidence gating alone will not catch errors. Warm inference averaged 35.8 ms per utterance (P95 62.4 ms) plus 27.4 ms audio extraction on this machine. On the bundled demo clips, `demo_duplicate_charge.wav` was classified as anger with score 1.0 while `customer_call.wav` was classified as joy with score 1.0.

This means speech emotion is usable only as a weak, supplementary cue: the existing conservative tone layer should keep treating conflicts and unsupported labels carefully, and the reported confidence should not be read as calibrated probability. MELD is acted TV dialogue and these benchmarks do not establish accuracy on real customer microphones or spontaneous support calls.

### Reproduce the speech calibration and demo

The following calibration results and reproduction commands describe the original SpeechBrain classifier. The [current pilot](meld-av.md) uses `models/meld_av/speech_calibration.json` by default.

For the original model, temperature 18.430 reduced ten-bin expected calibration error from .563 to .097 on 2,610 MELD test turns, including predictions scored exactly 1.0 in the final bin. Negative log likelihood on 2,211 supported-label turns fell from 10.166 to 1.205. Accuracy (.426), macro F1 (.210) and top-two accuracy (.641) were unchanged. The live-call test passed separately with 1.65, .95, .95 and .87 seconds from final transcript to first audio, including reconnect and billing handoff checks.

From the full project with the local MELD data, existing model caches and Python 3.11 virtual environment, run these separately to limit memory use:

```sh
HF_HUB_OFFLINE=1 venv/bin/python -m tests.calibrate_speech
HF_HUB_OFFLINE=1 venv/bin/python -m tests.evaluate_emotion
HF_HUB_OFFLINE=1 venv/bin/python -m scripts.build_speech_demo
venv/bin/python -m unittest tests.test_speech_demo
```

The calibration file is `models/research/speech_calibration.json` (override with `EMPATH_SPEECH_CALIBRATION`; `off` bypasses scaling). The default fallback temperature is 1. Raw scores stay in analysis. The development CSV contains 1,109 annotations; 1,108 had audio, with `dia110_utt7.mp4` missing. The fit minimizes negative log likelihood on the four supported classes. The dev sweep selects the highest precision for anger/sadness with at least 5% coverage among the candidates. At 0.55 it flagged 153 clips (47.1% precision, 27.3% recall). The same floor applies to joy conflicts; this is a policy choice. The separate text-plus-speech proxy flagged only one of 138 cached test turns (one of 34 negative labels), too few to establish a precision improvement. It excludes explicit wording and uses the annotated transcript. See the [demo instructions](speech-demo.md).

Graph-only uses lexical/entity linking, without sentence embeddings. Traversal relevance (returned edges with a gold chunk / returned edges) was .359. On the seven authored procedure/policy files, extraction P/R/F1 were 1.00 for 20 canonical entities and 21 domain assertions, including typed escalation links for delivery, sign-in, duplicate-charge, return and wrong-order issues. These labels exercise the hand-authored extraction vocabulary, not general language understanding. The payment fixture passed verbatim faithfulness, required-source correctness, context retention and warranted escalation checks; both unsupported questions abstained. The billing regression tests cover short payment answers, repeated payment phrases routed to the focused clarification and human offer, and the charge-versus-failed-payment branches. The invoice regression tests cover the download-versus-mismatch distinction, both wrong-invoice phrasings, the cited amount review and the graph escalation edges. Conversation-context tests cover captured order references, declining a human offer, retrying a pending billing question after unclear speech, short topic corrections, and the full delivery-to-payment escalation path. Emotion-response tests cover explicit frustration/confusion framing, low-confidence and modality-disagreement fallback, deferred voice text cues, opt-out behavior and sustained-negative human offers without automatic tickets. The benchmark is too small to establish general retrieval or production reliability.
