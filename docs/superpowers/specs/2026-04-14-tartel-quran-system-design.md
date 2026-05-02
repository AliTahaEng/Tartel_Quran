# Tartel Quran — Full System Design Spec
**Date:** 2026-04-14  
**Version:** 1.0  
**Status:** Approved  
**Scope:** All 5 sub-projects (SP1–SP5), end-to-end

---

## 1. Project Summary

A **virtual Tajweed teacher** — a real-time AI system that replicates the corrective function of a human Qari during Talaqqi sessions. Goes three layers deep:

- **Layer 1 — Word accuracy:** right words, right order (foundation)
- **Layer 2 — Makhaarij:** correct articulation point for each of the 29 Arabic consonants across 17 points
- **Layer 3 — Tajweed rules:** Madd timing, Ghunnah nasalization, Noon/Meem Sakinah assimilation, Qalqalah echo, Tafkheem/Tarqeeq weight

**Critical Islamic distinction driving all feedback design:**
- **Lahn Jaliyy** — clear errors that change meaning (wrong letter/vowel, added/dropped letter). Haram to make knowingly. Treated as critical, must be corrected.
- **Lahn Khafiyy** — subtle violations of Tajweed beautification (insufficient Madd, weak Qalqalah, missing Ghunnah). Important but non-critical.

**Target platform:** Web app first (React frontend + FastAPI backend), mobile (Flutter) in a future cycle.  
**Development:** Solo project, Python 3.12, cloud GPU for training (local: GTX 1650 4GB — inference only).

---

## 2. Sub-Project Decomposition

Each sub-project delivers a standalone testable artifact. They are strictly sequential.

| SP | Name | Deliverable | Weeks |
|---|---|---|---|
| SP1 | Data Pipeline | Datasets, phonemizer, Tajweed index, FSTs, ESPnet2 manifests | 1–6 |
| SP2 | Model Training | Trained Wav2Vec2-BERT + Multi-Level CTC checkpoint | 5–14 |
| SP3 | Inference Engine | `tartel.engine` Python package: audio → structured error report | 12–18 |
| SP4 | Backend API | FastAPI + WebSocket server + LitServe engine server | 16–22 |
| SP5 | Web Application | React frontend with full Tajweed teacher UI/UX | 20–28 |

---

## 3. End-to-End System Architecture

```
User speaks
    │
    ▼
[Web Browser]
  WebRTC getUserMedia → AudioWorklet → 16kHz float32 PCM → WebSocket chunks
    │
    ▼
[Application Server — FastAPI :8001]
  WebSocket /ws/recite
  POST /search            ← phonetic fuzzy search (auto ayah detection)
  POST /correct           ← full analysis
  GET  /progress/{uid}
  GET  /reference-audio/{surah}/{ayah}
    │
    ▼
[Engine Server — LitServe :8000]
  POST /predict           ← audio → phonemes + Sifat logits
    │
    ▼
[Inference Pipeline — tartel.engine]

  1. AudioPreprocessor
     VAD (Silero) → RNNoise denoising → 16kHz mono PCM
     → 320ms chunks with 80ms stride

  2. StreamingEncoder
     Wav2Vec2-BERT (facebook/w2v-bert-2.0, 600M params)
     Dynamic chunk causal masking → contextualised frame embeddings

  3. Pass 1: CTC Streaming Decoder  [every 320ms chunk]
     Linear head → softmax → FST-constrained prefix beam search (beam=10)
     → partial phoneme hypotheses → word tracking pushed to UI via WebSocket
     Latency target: ~200ms

  4. Multi-Level CTC Sifat Heads  [same forward pass as Pass 1]
     10 linear heads (one per Sifat dimension, vocab 3–4 classes each)
     → per-phoneme Sifat predictions (Ghunnah, Hams/Jahr, Tafkheem/Taqeeq,
        Qalqalah, Shidda/Rakhawa, Itbaq, Safeer, Istitala, Tafashie, Tikraar)

  5. Pass 2: Attention Rescoring Decoder  [triggered at waqf — 500ms silence]
     Transformer decoder (6L, 4H) → rescore top-10 CTC hypotheses
     Full bidirectional attention over accumulated encoder states
     → final phoneme sequence
     Latency target: ~500ms total

  6. Forced Aligner
     CTC segmentation (Viterbi on CTC posteriors)
     → (phoneme, start_ms, end_ms, confidence) per phoneme

  7. Duration Extractor
     Madd duration (natural ~300ms, obligatory ~600-1000ms, necessary ~1200ms)
     Ghunnah duration (~300-400ms = 2 counts)
     Shaddah gemination (~2× single consonant)

  8. Waqf Detector
     VAD silence + prosodic analysis (pitch drop, energy decay)
     → Qalqalah Kubra (waqf) vs Sughra (mid-word) classification

  9. Error Detection Engine
     Edit-distance alignment (predicted vs canonical phoneme sequence)
     → substitution / deletion / insertion errors
     Makhaarij classifier: maps substitution to 17 articulation points × 5 groups
     Vowel/Harakat checker: fathah/dammah/kasrah/sukoon/shaddah/tanween
     Duration validator: compare measured vs expected per Madd type

  10. Tajweed Rule Verification  [parallel modules]
      Noon Sakinah: Izhar / Idgham+Ghunnah / Idgham-Ghunnah / Iqlab / Ikhfaa
        ← Ghunnah Sifat head + phoneme sequence
      Meem Sakinah: Idgham Shafawi / Ikhfaa Shafawi / Izhar Shafawi
        ← Ghunnah Sifat head
      Qalqalah: Sughra / Kubra
        ← Qalqalah Sifat head + waqf detector
      Madd types: Tabee'i / Wajib Muttasil / Jaiz Munfasil / Lazim /
                  Aarid Lissukoon / Leen
        ← duration measurements
      Lam rules: Shamsiyyah / Qamariyyah / Lam-Allah
        ← phoneme sequence
      Tafkheem/Tarqeeq: 7 heavy letters + conditional Raa
        ← Tafkheem/Taqeeq Sifat head

  11. Error Classifier
      Lahn Jaliyy vs Lahn Khafiyy (per rule type + error magnitude)
      Confidence scoring (threshold 0.7, configurable)
      explain_error() via quran-transcript library

    │
    ▼
[Structured Error Report — JSON]
  {words: [{uthmani, status, errors: [{phoneme_pos, predicted, expected,
            rule, severity, confidence}]}], sifat_predictions, processing_ms}
    │
    ▼
[Application Server]
  WebSocket push → UI updates word colours in real time
  Final report → Feedback view rendered
```

**Latency budget:**

| Stage | Target | Mode |
|---|---|---|
| Audio capture + VAD | 30ms | Continuous |
| Preprocessing | 20ms | Per chunk |
| Encoder (quantized) | 100ms | Per chunk |
| CTC Pass 1 + FST | 50ms | Per chunk |
| **Total live tracking** | **~200ms** | Pass 1 only |
| Attention Pass 2 rescore | 100ms | At waqf |
| Tajweed analysis | 70ms | Parallel |
| Error classification | 30ms | At waqf |
| UI rendering | 50ms | At waqf |
| **Total full analysis** | **~500ms** | At waqf |

---

## 4. SP1: Data Pipeline

### 4.1 Project Structure

```
tartel-quran/
├── config/
│   └── pipeline.yaml            # all paths, URLs, thresholds
├── data/
│   ├── raw/                     # downloaded originals (gitignored)
│   │   ├── quran_text/
│   │   ├── everyayah/
│   │   ├── iqraeval/
│   │   └── commonvoice_ar/
│   └── processed/               # pipeline outputs (gitignored)
│       ├── phonemes/            # per-ayah phoneme + Sifat sequences (JSON)
│       ├── tajweed_index/       # SQLite: rule annotations per position
│       ├── fsts/                # compiled .fst binaries per ayah
│       ├── audio/               # preprocessed 16kHz WAV segments
│       ├── manifests/           # per-dataset JSON lines
│       └── splits/              # train.jsonl / val.jsonl / test.jsonl
├── scripts/
│   └── data/
│       ├── 01_setup_quran_text.py
│       ├── 02_phonemize.py
│       ├── 03_build_tajweed_index.py
│       ├── 04_download_datasets.py
│       ├── 05_preprocess_audio.py
│       ├── 06_tasmeea_verify.py
│       ├── 07_extract_sifat_labels.py
│       ├── 08_build_fsts.py
│       └── 09_create_splits.py
├── src/
│   └── tartel/
│       ├── __init__.py
│       ├── phonemizer/          # QPS + IqraEval wrappers + benchmark
│       ├── tajweed/             # rule index builder + Moshaf config
│       ├── fst/                 # FST construction + OpenFST compilation
│       └── data/                # dataset utils + manifest generation
├── tests/
│   └── data/
├── docs/
│   └── superpowers/specs/
├── notebooks/                   # exploratory only
└── requirements/
    ├── base.txt
    ├── data.txt                 # pipeline deps (no torch)
    └── dev.txt
```

### 4.2 Pipeline Stages

**01 — Quranic Text Setup**  
Download Tanzil corpus (6,236 ayaat, full tashkeel, Hafs an Asim). Store as structured JSON per ayah: `{surah_num, ayah_num, uthmani_text, imlaei_text, word_count}`. Single source of truth for all downstream stages.

**02 — Phonemizer Benchmark**  
Run both candidates on the same 10-Surah validation set:
- QPS via `quran-transcript` (43-phoneme inventory)
- IqraEval via NeurIPS 2025 MusIML (68-phoneme inventory)

Compare on: Tajweed distinction coverage, PER on professional alignment, Sifat annotation completeness. Output benchmark report. Write winning phoneme sequences for all 6,236 ayaat + export `MoshafAttributes` configuration (42+ Hafs micro-parameters).

**03 — Tajweed Rule Index**  
Precompute per-position annotations for all 6,236 ayaat. SQLite schema:
```sql
CREATE TABLE tajweed_index (
  surah INTEGER, ayah INTEGER, phoneme_pos INTEGER,
  rule_category TEXT, rule_subtype TEXT,
  expected_duration_min_ms INTEGER, expected_duration_max_ms INTEGER,
  nasalization_required BOOLEAN, articulation_constraint TEXT,
  lahn_severity TEXT  -- 'jaliyy' or 'khafiyy'
);
```
Covers all 8 rule categories: Noon Sakinah (5 subtypes), Meem Sakinah (3), Qalqalah (2), Madd (6 types), Lam (3), Tafkheem/Tarqeeq, Ghunnah, Waqf markers.

**04 — Dataset Download**  
Download with progress tracking + SHA256 checksum verification:
- EveryAyah (829h, 36 reciters) — per-reciter MP3s from everyayah.com
- IqraEval train set (79h, 74K clips with phoneme error labels)
- IqraEval TTS augmentation (52h synthetic mispronounced speech)
- CommonVoice Arabic (~100h, via HuggingFace `datasets`)
- IQRA 2026 Extra (conditional — skip with warning if unavailable)

**05 — Audio Preprocessing**  
Resample to 16kHz mono PCM, normalize amplitude, segment EveryAyah at ayah boundaries, apply RNNoise denoising to learner recordings (IqraEval). Output: per-segment `.wav` + metadata JSON `{path, duration_ms, surah, ayah, reciter, dataset_source}`.

**06 — Tasmeea Verification**  
Run Tasmeea algorithm (from quran-muaalem) on EveryAyah Whisper-transcribed text. Cross-check against canonical mushaf text via phonetic similarity. Flag low-confidence utterances to `review_queue.json`. Output: `verified_manifest.json` per reciter.

**07 — Sifat Label Extraction**  
Use `quran-transcript` annotation pipeline to extract per-phoneme labels for all 10 Sifat dimensions across all training audio. These are Multi-Level CTC training targets for SP2.

**08 — FST Construction**  
Build weighted FST per ayah (three arc types):
- Canonical path (weight 1.0)
- Mispronunciation substitution arcs (weight 0.3–0.7) from IqraEval confusion matrix
- Deletion/insertion arcs (weight 0.1–0.3)

Compile with OpenFST: epsilon removal → determinization → minimization. Parallelized across CPU cores. Output: 6,236 compiled `.fst` binaries.

**09 — Split Creation**  
Train/val/test splits with constraints: no speaker overlap, balanced Tajweed rule category representation in val/test, mispronounced speech distributed across all splits. Output: `train.jsonl`, `val.jsonl`, `test.jsonl` in ESPnet2 format:
```json
{"key": "everyayah_abdulbasit_002_001", "wav": "data/processed/audio/...", 
 "text": "بِسْمِ", "phonemes": "b i s m i", 
 "sifat": {"ghonna": [0,0,1,...], "tafkheem": [0,1,0,...]},
 "duration": 2.3, "dataset": "everyayah"}
```

### 4.3 Idempotency & Error Handling
Every script checks for existing outputs before re-running. If a stage's output directory is non-empty, it prints a summary and skips unless `--force` flag is passed. All errors are logged to `logs/pipeline.log` with stage name + timestamp. Failed downloads retry up to 3 times with exponential backoff.

---

## 5. SP2: Model Training

### 5.1 Architecture
**Encoder:** `facebook/w2v-bert-2.0` (600M params), retrained with dynamic chunk causal attention masks (chunk size 320ms = 20 frames at 10ms frame shift).

**Output heads (Multi-Level CTC):**
- 1 phoneme CTC head (43 or 68 tokens depending on SP1 benchmark winner)
- 10 Sifat CTC heads (vocab 3–4 per head)
- Loss weights: phoneme=0.40, each Sifat head=0.06

**Pass 2:** Transformer attention decoder (6L, 4H), triggered at waqf, rescores top-10 CTC hypotheses.

**Language model:** 5-gram phoneme LM trained on all 6,236 ayaat phoneme sequences, integrated via shallow fusion during CTC beam search.

### 5.2 Training Stages

| Stage | Data | Epochs | LR | Goal |
|---|---|---|---|---|
| 1 — Arabic adapt | CommonVoice AR (~100h) | 10 | 3e-5 | Adapt SSL to Arabic phonemes |
| 2 — Quranic recitation | EveryAyah (829h) | 20 | 1e-5 | Learn correct Makhaarij + Tajweed acoustics |
| 3 — Mispronunciation | IqraEval (79h + 52h TTS) | 10 | 5e-6 | Distinguish correct vs incorrect |

**Framework:** ESPnet2 on cloud GPU (min. 1× A100 40GB or 4× T4 16GB).  
**Evaluation benchmark:** QuranMB.v2 — PER < 1% (professional), mispronunciation F1 > 0.75.  
**Baseline comparison:** `obadx/muaalem-model-v3_0` on identical test splits.

---

## 6. SP3: Inference Engine

Standalone Python package `tartel.engine`. No web framework dependency. Takes waveform + ayah reference, returns structured error report.

**Key modules:**
- `AudioPreprocessor` — VAD, denoising, 16kHz chunking
- `StreamingEncoder` — Wav2Vec2-BERT with chunk causal masking
- `CTCDecoder` — FST-constrained Pass 1, real-time partial results
- `SifatDecoder` — Multi-Level CTC head outputs → per-phoneme Sifat predictions
- `AttentionRescorer` — Pass 2 at waqf
- `ForcedAligner` — CTC segmentation → phoneme timestamps
- `DurationExtractor` — Madd/Ghunnah/Shaddah duration measurements
- `WaqfDetector` — VAD + prosodic analysis, Kubra/Sughra classification
- `ErrorDetector` — edit distance + Makhaarij + Harakat + duration validation
- `TajweedVerifier` — all rule modules (Noon Sakinah, Meem Sakinah, Qalqalah, Madd, Lam, Tafkheem)
- `ErrorClassifier` — Lahn Jaliyy/Khafiyy + confidence scoring

**Output schema:**
```json
{
  "words": [
    {
      "uthmani": "الرَّحْمَٰنِ",
      "word_idx": 2,
      "status": "lahn_khafiyy",
      "errors": [
        {
          "phoneme_pos": 3,
          "predicted_phoneme": "r_light",
          "expected_phoneme": "r_heavy",
          "rule_name": "Tafkheem Raa",
          "rule_category": "tafkheem_tarqeeq",
          "severity": "lahn_khafiyy",
          "confidence": 0.91,
          "explanation": "Raa preceded by fathah requires heavy pronunciation"
        }
      ]
    }
  ],
  "sifat_predictions": {
    "tafkheem_or_taqeeq": ["light", "heavy", "contextual_heavy", ...],
    "ghonna": ["absent", "present", ...]
  },
  "summary": {
    "total_errors": 3,
    "lahn_jaliyy_count": 0,
    "lahn_khafiyy_count": 3,
    "overall_score": 87
  },
  "processing_ms": 480
}
```

---

## 7. SP4: Backend API

**Two-server architecture:**

**Engine server (LitServe, :8000)**
Hosts trained model on GPU. Dynamic batching for concurrent users.  
Endpoints: `POST /predict`, `GET /health`.

**Application server (FastAPI, :8001)**  
Endpoints:
- `WebSocket /ws/recite` — streams audio chunks, pushes back word tracking + final error report
- `POST /search` — phonetic fuzzy search (Levenshtein) for auto ayah detection
- `POST /correct` — full analysis for a completed recitation
- `GET /progress/{user_id}` — historical accuracy across sessions
- `GET /reference-audio/{surah}/{ayah}/{reciter}` — EveryAyah playback proxy

**Database:** SQLite (dev) / PostgreSQL (production).  
Schema: `users`, `sessions`, `recitation_errors`, `progress_snapshots`.

**Tajweed Rule Index:** Loaded at startup as read-only SQLite connection (from SP1 output).

---

## 8. SP5: Web Application

**Stack:** React + TypeScript, Tailwind CSS, WebSocket client.

**Views:**

*Recitation view:*  
Uthmani mushaf text (right-to-left, `Noto Naskh Arabic` font), word-by-word colour coding updated in real time via WebSocket (green/yellow/red). Record/stop button, waveform visualizer, waqf detection indicator. Surah/ayah selector + auto-detect toggle.

*Feedback view:*  
Error list grouped by severity. Each error expands to: phoneme comparison panel, SVG Makhraj articulation diagram, Tajweed rule explanation (Arabic + English), audio comparison player (user recording vs EveryAyah reference at 0.5–1.5× speed).

*Progress dashboard:* Per-Surah accuracy chart, per-rule error frequency trends, most-confused phoneme pairs, Madd duration consistency timeline, overall score history.

*Practice mode:* Loop single word/phrase, instant feedback, isolated from full-ayah context.

*Settings:* MoshafAttributes configuration (Madd length preferences, Ghunnah strictness), preferred Qari for reference audio, error reporting threshold (strict/moderate/lenient), cloud vs on-device inference toggle.

---

## 9. Data Flow Summary (SP1 outputs → downstream)

```
SP1 outputs                    Consumed by
─────────────────────────────────────────────
phonemes/*.json              → SP2 training labels, SP3 inference reference
tajweed_index.sqlite         → SP3 TajweedVerifier, SP4 API startup
fsts/*.fst                   → SP3 CTCDecoder (FST-constrained beam search)
splits/train.jsonl           → SP2 ESPnet2 training recipe
splits/val.jsonl             → SP2 evaluation
splits/test.jsonl            → SP2 final benchmark
audio/processed/             → SP2 training, SP3 reference audio playback
MoshafAttributes config      → SP3 ErrorClassifier thresholds, SP5 settings
```

---

## 10. Testing Strategy

| Layer | Method |
|---|---|
| SP1 scripts | Unit tests per stage: output schema validation, phoneme count checks, FST arc count sanity |
| SP2 model | PER + F1 on held-out test set; ablation vs muaalem baseline |
| SP3 engine | End-to-end test with 10 annotated recitations (5 expert, 5 learner); assert error positions match expert annotations |
| SP4 API | Integration tests: WebSocket streaming latency < 200ms Pass 1, < 500ms full; load test 10 concurrent users |
| SP5 web | Manual test of golden path: select ayah → recite → see errors; browser compatibility (Chrome, Firefox, Safari) |
| Expert validation | 3–5 Ijazah holders evaluate 100 ayaat × 10 learners; measure agreement rate with system diagnoses |

---

## 11. Key Open Questions (resolved in plan)

1. **Phoneme inventory:** QPS (43) vs IqraEval (68) — decided by SP1 Stage 02 benchmark.
2. **EveryAyah access:** Must be scraped from everyayah.com per-reciter; no single bulk download available. Script 04 handles this.
3. **IqraEval dataset access:** Requires registration with competition organisers. Must be obtained before SP1 Stage 04.
4. **Cloud GPU platform:** User confirmed access; specific platform TBD — training scripts written to be platform-agnostic (ESPnet2 + standard PyTorch).
5. **OpenFST on Windows:** OpenFST is Linux-native; FST construction (SP1 Stage 08) and ESPnet2 training (SP2) must run on a Linux cloud VM or WSL2. All other SP1 scripts (01–07, 09) and SP3–SP5 run natively on Windows. The project structure is designed so Linux-only stages are isolated to specific numbered scripts.
