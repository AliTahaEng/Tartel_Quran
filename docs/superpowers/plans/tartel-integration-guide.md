# Tartel Quran - Full System Integration Guide

**Date:** April 20, 2026  
**Version:** 1.0  
**Status:** Ready for Implementation  

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Architecture Overview](#2-architecture-overview)
3. [Integration Points](#3-integration-points)
4. [Quick Start Guide](#4-quick-start-guide)
5. [API Contract Specifications](#5-api-contract-specifications)
6. [Real-time Streaming Protocol](#6-real-time-streaming-protocol)
7. [Error Handling Strategy](#7-error-handling-strategy)
8. [State Synchronization](#8-state-synchronization)
9. [Testing Integration Scenarios](#9-testing-integration-scenarios)
10. [Deployment Checklist](#10-deployment-checklist)

---

## 1. System Overview

### Complete System Stack

```
FRONTEND LAYER (SP5 - React)
                    │
                    ├─── REST API Calls ────┐
                    │                        │
                    └─── WebSocket Stream ──┐
                                            │
                                            ▼
BACKEND API LAYER (SP4 - FastAPI)
    ├─── /api/v1/analyze
    ├─── /api/v1/history
    ├─── /api/v1/statistics
    ├─── /ws/stream
    └─── Auth & User Management
                    │
                    ▼
INFERENCE ENGINE (SP3)
    ├─── Audio Preprocessing
    ├─── Real-time Encoding
    ├─── CTC Decoding
    ├─── Sifat Analysis
    └─── Tajweed Verification
                    │
                    ▼
DATA & MODEL LAYER (SP1 & SP2)
    ├─── Processed Datasets
    ├─── Trained Model Checkpoint
    ├─── Tajweed Rule Index (SQLite)
    ├─── FST Grammar Models
    └─── Training Infrastructure
```

### Key Technology Integrations

| Layer | Technology | Purpose | Version |
|-------|-----------|---------|---------|
| Frontend | React 18 + TypeScript | UI/UX | ^18.2.0 |
| State Mgmt | Zustand | App state | ^4.4.0 |
| HTTP Client | Axios | REST API calls | ^1.6.0 |
| Real-time | Native WebSocket | Audio streaming | ws:// |
| Styling | Tailwind CSS | UI styling | ^3.3.0 |
| Backend | FastAPI | Web server | ^0.0.0 |
| Inference | PyTorch | Model execution | ^2.0.0 |
| Database | SQLite | Data persistence | 3.x |

---

## 2. Architecture Overview

### Component Interaction Diagram

```
┌────────────────────────────────────────────────────────────┐
│                    React Frontend (SP5)                    │
├────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────────────────┐       ┌──────────────────────┐   │
│  │   UI Components     │       │  State Management    │   │
│  │ ├─ Recording View   │◄─────►│ ├─ Auth Store       │   │
│  │ ├─ Feedback View    │       │ ├─ UI Store        │   │
│  │ ├─ Dashboard        │       │ ├─ Analysis Store   │   │
│  │ ├─ Practice Mode    │       │ └─ Settings Store   │   │
│  │ └─ Settings         │       └──────────────────────┘   │
│  └──────────┬──────────┘                                   │
│             │                                               │
│  ┌──────────▼──────────────────────────────────────────┐  │
│  │         API Client Layer (Axios + WebSocket)       │  │
│  │  ┌──────────────────┐      ┌─────────────────────┐ │  │
│  │  │ REST Endpoints   │      │  WebSocket Client   │ │  │
│  │  │ • analyze        │      │  • sendAudioChunk   │ │  │
│  │  │ • history        │      │  • onWordUpdate     │ │  │
│  │  │ • statistics     │      │  • onFinalReport    │ │  │
│  │  └──────────────────┘      └─────────────────────┘ │  │
│  └──────────┬─────────────────────────────────────────┘  │
│             │                                              │
│  ┌──────────▼──────────────────────────────────────────┐  │
│  │      Audio Processing & Utilities                  │  │
│  │  • Encoding/Decoding  • Visualization             │  │
│  │  • Normalization      • Formatting                │  │
│  │  • Chunking           • Validation                │  │
│  └──────────┬─────────────────────────────────────────┘  │
│             │                                              │
└─────────────┼──────────────────────────────────────────────┘
              │
              │ HTTP + WebSocket
              │
┌─────────────▼──────────────────────────────────────────────┐
│              FastAPI Backend (SP4)                         │
├────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────────────────────┐  ┌────────────────────────┐  │
│  │  REST API Server        │  │  WebSocket Manager    │  │
│  │  (Uvicorn on port 8000) │  │  (Real-time Stream)   │  │
│  │                         │  │                       │  │
│  │  POST /api/v1/analyze   │  │  WS /ws/stream       │  │
│  │  GET /api/v1/history    │  │  - Audio Chunks      │  │
│  │  GET /api/v1/statistics │  │  - Live Updates      │  │
│  │  DELETE /api/v1/history │  │  - Final Reports     │  │
│  │  GET /health            │  │  - Error Messages    │  │
│  └────────┬────────────────┘  └──────────┬───────────┘  │
│           │                               │                │
│  ┌────────▼───────────────────────────────▼────────────┐  │
│  │        Inference Engine Interface (SP3)            │  │
│  │  ┌──────────────────────────────────────────────┐  │  │
│  │  │  TartelInferenceEngine                       │  │  │
│  │  │  ├─ audio_preprocess()                      │  │  │
│  │  │  ├─ stream_encode(chunks)                   │  │  │
│  │  │  ├─ decode_ctc(logits)                      │  │  │
│  │  │  ├─ analyze_sifat(features)                 │  │  │
│  │  │  ├─ verify_tajweed(phonemes)                │  │  │
│  │  │  └─ generate_analysis()                     │  │  │
│  │  └──────────────────────────────────────────────┘  │  │
│  └────────┬─────────────────────────────────────────┘  │
│           │                                              │
│  ┌────────▼─────────────────────────────────────────┐  │
│  │    SQLite Database Layer                        │  │
│  │  ├─ User Sessions & History                    │  │
│  │  ├─ Analysis Results & Errors                  │  │
│  │  ├─ Tajweed Rule Index                         │  │
│  │  └─ Progress Tracking                          │  │
│  └─────────────────────────────────────────────────┘  │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

---

## 3. Integration Points

### 3.1 REST Endpoints Integration

#### Endpoint: POST /api/v1/analyze

**Purpose:** Upload audio file for complete analysis

**Frontend Call:**
```typescript
import { analyzeAudio } from '@/api/endpoints'

const file = await getRecordedAudioFile()
const result = await analyzeAudio(file, 'user123', 1, 1) // Surah 1, Ayah 1

// Result structure:
{
  analysisId: 'uuid',
  status: 'completed',
  totalWords: 7,
  errorsFound: 2,
  errorDetails: [
    {
      id: 'err1',
      wordIdx: 2,
      phonemePos: 5,
      predictedPhoneme: 'ɑ',
      expectedPhoneme: 'æ',
      ruleName: 'Noon Sakinah',
      severity: 'high',
      confidence: 0.95,
      suggestion: 'Check Makhraj emission point'
    }
  ],
  overallScore: 0.71,
  timestamp: 1713607200000
}
```

**Backend Implementation (already done in SP4):**
```python
@app.post("/api/v1/analyze")
async def analyze_audio(
    file: UploadFile,
    user_id: str,
    surah: int,
    ayah: int
) -> AnalysisResult:
    # 1. Receive audio file
    # 2. Preprocess (resample, normalize)
    # 3. Pass to inference engine (SP3)
    # 4. Store results in database
    # 5. Return analysis
```

**Integration Checklist:**
- ✅ Endpoint exists and returns correct schema
- ✅ User authentication validated
- ✅ Error handling for invalid files
- ✅ Database persistence of results
- ⚠️ Frontend: Show loading spinner during upload
- ⚠️ Frontend: Display error messages for failures

#### Endpoint: GET /api/v1/history/{user_id}

**Purpose:** Retrieve user's analysis history

**Frontend Call:**
```typescript
import { getUserHistory } from '@/api/endpoints'

const history = await getUserHistory('user123', 50, 0)

// Result structure:
{
  sessions: [
    {
      id: 'session1',
      userId: 'user123',
      surah: 1,
      ayah: 1,
      startedAt: '2026-04-20T10:30:00Z',
      completedAt: '2026-04-20T10:35:00Z',
      totalErrors: 2,
      lahnJaliyyCount: 1,
      lahnKhafiyyCount: 1,
      overallScore: 0.71
    }
  ],
  totalCount: 45,
  nextOffset: 50
}
```

**Integration Points:**
- Used in Dashboard view for recent sessions
- Pagination support (limit, offset)
- Sorting by date (most recent first)
- Filtering capability (optional enhancement)

#### Endpoint: GET /api/v1/statistics/{user_id}

**Purpose:** Get aggregated statistics for dashboard

**Frontend Call:**
```typescript
import { getUserStatistics } from '@/api/endpoints'

const stats = await getUserStatistics('user123')

// Result structure:
{
  totalSessions: 45,
  averageScore: 0.82,
  totalHoursLogged: 23.5,
  errorDistribution: {
    'Noon Sakinah': 12,
    'Meem Sakinah': 8,
    'Qalqalah': 5,
    'Tajweed Rules': 20
  },
  trends: [
    { date: '2026-04-20', score: 0.85 },
    { date: '2026-04-19', score: 0.78 },
    // ... more data points
  ]
}
```

**Display in Frontend:**
- Line chart of score trends
- Pie chart of error distribution
- Summary cards (total sessions, hours, avg score)

### 3.2 WebSocket Integration

#### Real-time Audio Streaming Protocol

**Connection Initialization:**
```typescript
// Frontend: Connect to WebSocket
const ws = getWebSocketClient()
await ws.connect() // Connects to ws://localhost:8000/ws/stream

// Register event handlers
ws.onWordUpdate((msg) => {
  // Update word color in UI
  updateWordStatus(msg.wordIdx, msg.status)
})

ws.onFinalReport((msg) => {
  // Show final analysis
  showFinalAnalysis(msg)
})
```

**Streaming Flow:**

```
1. User clicks "Start Recording"
   │
   ▼
2. Browser: Capture audio via MediaRecorder
   │
   ▼
3. Split audio into 80ms chunks
   │
   ▼
4. Every 80ms: Send chunk via WebSocket
   ┌────────────────────────────┐
   │ {                          │
   │   type: 'audio_chunk',     │
   │   data: 'base64_audio',    │
   │   user_id: 'user123',      │
   │   timestamp: 1234567890    │
   │ }                          │
   └────────────────────────────┘
   │
   ▼
5. Backend SP3 Engine: Process chunk
   ├─ Encode with Wav2Vec2-BERT
   ├─ Decode phonemes with CTC
   ├─ Extract Sifat features
   └─ Verify Tajweed rules
   │
   ▼
6. For each word detected: Send update
   ┌────────────────────────────┐
   │ {                          │
   │   type: 'word_update',     │
   │   word_idx: 2,             │
   │   word_text: 'الرَّحْمَٰنِ',│
   │   status: 'correct',       │
   │   severity: null           │
   │ }                          │
   └────────────────────────────┘
   │
   ▼
7. Frontend: Color code word in real-time
   │
   ▼
8. When recitation ends: Send final report
   ┌────────────────────────────────┐
   │ {                              │
   │   type: 'final_report',        │
   │   totalWords: 7,               │
   │   errorsFound: 2,              │
   │   errorDetails: [...],         │
   │   overallScore: 0.71           │
   │ }                              │
   └────────────────────────────────┘
   │
   ▼
9. Switch to Feedback view automatically
```

**Frontend Implementation:**

```typescript
// src/hooks/useAudioStreaming.ts
export function useAudioStreaming() {
  const { sendAudioChunk, isConnected } = useWebSocket()
  const recorder = useAudioRecording()
  const analysisStore = useAnalysisStore()

  const startStreaming = useCallback(async () => {
    recorder.startRecording()
    analysisStore.setIsAnalyzing(true)

    // Send audio chunks every 80ms
    const interval = setInterval(() => {
      if (recorder.audioData.length > 0) {
        const lastChunk = recorder.audioData[recorder.audioData.length - 1]
        const base64 = encodeAudioAsBase64(lastChunk)
        sendAudioChunk(base64, userId)
      }
    }, 80)

    return () => clearInterval(interval)
  }, [recorder, sendAudioChunk, analysisStore])

  return { startStreaming, stopStreaming: recorder.stopRecording }
}
```

---

## 4. Quick Start Guide

### 4.1 Development Environment Setup

```bash
# 1. Clone repositories
git clone https://github.com/your-org/tartel-backend.git
git clone https://github.com/your-org/tartel-frontend.git

# 2. Setup Backend (SP4)
cd tartel-backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt

# Start backend on port 8000
python run_api.py --reload
# Server running at http://localhost:8000
# API docs at http://localhost:8000/docs

# 3. In new terminal: Setup Frontend (SP5)
cd tartel-frontend
npm install

# Create .env.development
cat > .env.development << EOF
VITE_API_URL=http://localhost:8000
VITE_WS_URL=ws://localhost:8000/ws/stream
VITE_LOG_LEVEL=debug
EOF

# Start frontend dev server
npm run dev
# Frontend running at http://localhost:5173
```

### 4.2 Testing the Integration

```bash
# Terminal 1: Backend
cd tartel-backend
python run_api.py --reload
# Should see: "Uvicorn running on http://127.0.0.1:8000"

# Terminal 2: Frontend
cd tartel-frontend
npm run dev
# Should see: "VITE v5.0.0 ready in 300 ms"

# Terminal 3: Test API health
curl http://localhost:8000/health
# Should return: {"status": "ok"}

# Test file upload
curl -F "file=@test_audio.wav" \
     -F "user_id=test_user" \
     -F "surah=1" \
     -F "ayah=1" \
     http://localhost:8000/api/v1/analyze

# Open browser to http://localhost:5173
# Login and test recording feature
```

### 4.3 Verifying Backend Readiness

```bash
# 1. Check API endpoints are working
python validate_api.py

# 2. Check inference engine is loaded
python validate_inference.py

# 3. Check database is accessible
python -c "from src.api.database import Database; db = Database(); print('✓ Database OK')"

# 4. Check model checkpoint exists
python -c "from src.engine.model import load_model; model = load_model(); print('✓ Model OK')"
```

### 4.4 Troubleshooting Connection Issues

**Issue: WebSocket connection fails**
```bash
# Check if backend is accepting WebSocket connections
python -c "
import asyncio
import websockets

async def test():
    try:
        async with websockets.connect('ws://localhost:8000/ws/stream') as ws:
            print('✓ WebSocket connection OK')
    except Exception as e:
        print(f'✗ WebSocket error: {e}')

asyncio.run(test())
"
```

**Issue: CORS errors**
```python
# Add to fastapi app if needed (SP4)
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

**Issue: Audio not being processed**
```typescript
// Check WebSocket is connected in browser console
const ws = getWebSocketClient()
console.log('Connected:', ws.isConnected())

// Check audio data is being sent
console.log('Audio chunks:', audioData.length)

// Check browser console for errors
```

---

## 5. API Contract Specifications

### 5.1 Complete Request/Response Schemas

#### Installation of TypeScript definitions

```bash
# Copy type definitions to frontend
cp /path/to/backend/type_definitions.ts src/types/backend.ts
```

#### Request/Response Examples with Error Cases

```typescript
// SUCCESS: Analyze API
Request:
  POST /api/v1/analyze
  Content-Type: multipart/form-data
  Body:
    file: <binary audio data>
    user_id: "user123"
    surah: 1
    ayah: 1

Response (200):
  {
    "analysisId": "a1b2c3d4",
    "status": "completed",
    "totalWords": 7,
    "errorsFound": 2,
    "errorDetails": [...],
    "overallScore": 0.71,
    "timestamp": 1713607200000
  }

ERROR: Invalid audio file
Response (400):
  {
    "detail": "Invalid audio format. Expected WAV or WebM"
  }

ERROR: User not found
Response (401):
  {
    "detail": "User authentication failed"
  }

ERROR: Server error
Response (500):
  {
    "detail": "Internal inference engine error"
  }
```

### 5.2 Rate Limiting & Quotas

```python
# Backend rate limiting configuration
RATE_LIMITS = {
    "analyze": "100/hour",  # Per user
    "history": "1000/hour",
    "statistics": "600/hour",
    "stream": "unlimited",  # WebSocket is its own connection
}
```

**Frontend handling:**
```typescript
// Implement exponential backoff for rate limits
async function apiCallWithRetry(fn, maxRetries = 3) {
  for (let i = 0; i < maxRetries; i++) {
    try {
      return await fn()
    } catch (error) {
      if (error.response?.status === 429) { // Too Many Requests
        const delay = Math.pow(2, i) * 1000 // 1s, 2s, 4s
        await new Promise(r => setTimeout(r, delay))
      } else {
        throw error
      }
    }
  }
}
```

---

## 6. Real-time Streaming Protocol

### 6.1 Message Format Specification

```typescript
enum MessageType {
  AUDIO_CHUNK = 'audio_chunk',
  STREAM_START = 'stream_start',
  STREAM_END = 'stream_end',
  WORD_UPDATE = 'word_update',
  PARTIAL_RESULT = 'partial_result',
  ERROR = 'error',
  FINAL_REPORT = 'final_report',
  HEARTBEAT = 'heartbeat',
}

interface BaseMessage {
  type: MessageType
  timestamp: number
  sessionId?: string
}

interface AudioChunkMessage extends BaseMessage {
  type: MessageType.AUDIO_CHUNK
  data: string // base64 encoded PCM
  userId: string
}

interface WordUpdateMessage extends BaseMessage {
  type: MessageType.WORD_UPDATE
  wordIdx: number
  wordText: string
  phonemes: string[]
  status: 'correct' | 'error' | 'unclear'
  errors?: {
    type: string
    severity: 'low' | 'medium' | 'high'
    suggestion: string
  }[]
}

interface FinalReportMessage extends BaseMessage {
  type: MessageType.FINAL_REPORT
  totalDuration: number
  totalWords: number
  errorsFound: number
  errorDetails: DetailedError[]
  overallScore: number
  recommendations: string[]
}

interface DetailedError {
  wordIdx: number
  phonemePos: number
  predicted: string
  expected: string
  ruleName: string
  severity: 'low' | 'medium' | 'high'
  explanation: string
  suggestion: string
}
```

### 6.2 Connection State Machine

```
        ┌─────────────┐
        │  CLOSED     │
        └──────┬──────┘
               │ aws.connect()
               ▼
        ┌─────────────┐
   ┌────│  CONNECTING │───┐
   │    └─────────────┘  │
   │                      │
   │  onopen             │  onerror
   │    │                │
   │    ▼                ▼
   │ ┌──────────┐   ┌──────────┐
   │ │  OPEN    │   │  FAILED  │
   │ └────┬─────┘   └────┬─────┘
   │      │              │
   │      │ sendMessage  │ reconnect after delay
   │      │ (stream ok)  │
   │      │              │
   │      ▼              │
   │ ┌──────────┐        │
   │ │STREAMING │        │
   │ └────┬─────┘        │
   │      │              │
   │   onclose          │
   │      │              │
   │      └──────────────┴─→ CLOSED
   │
   └─────────────────────────→ CLOSED (cleanup)
```

---

## 7. Error Handling Strategy

### 7.1 Error Categories

```typescript
enum ErrorCategory {
  NETWORK = 'NETWORK',           // Connection issues
  AUDIO = 'AUDIO',               // Audio recording/processing
  VALIDATION = 'VALIDATION',     // Input validation
  INFERENCE = 'INFERENCE',       // Model processing
  DATABASE = 'DATABASE',         // Data storage
  AUTHENTICATION = 'AUTH',       // User auth issues
  RATE_LIMIT = 'RATE_LIMIT',     // API rate limiting
  UNKNOWN = 'UNKNOWN',           // Unexpected errors
}

interface AppError extends Error {
  category: ErrorCategory
  statusCode?: number
  retryable: boolean
  userMessage: string
  technicalMessage: string
}
```

### 7.2 Error Recovery Strategies

```typescript
// Retry with exponential backoff
async function retryWithBackoff(
  fn: () => Promise<T>,
  maxRetries = 3,
  baseDelay = 1000
): Promise<T> {
  let lastError: Error | null = null

  for (let attempt = 0; attempt < maxRetries; attempt++) {
    try {
      return await fn()
    } catch (error) {
      lastError = error
      if (attempt < maxRetries - 1) {
        const delay = baseDelay * Math.pow(2, attempt)
        await new Promise((resolve) => setTimeout(resolve, delay))
      }
    }
  }

  throw lastError
}

// Fallback for WebSocket to polling
async function enablePollingFallback() {
  if (!ws.isConnected()) {
    // Switch to polling /ws/stream status endpoint
    // Fetch updates every 500ms instead of real-time
    setInterval(async () => {
      const updates = await getStreamUpdates()
      processUpdates(updates)
    }, 500)
  }
}

// Graceful degradation
async function analyzeWithFallback(file: File) {
  try {
    // Try real-time streaming first
    return await analyzeWithStreaming(file)
  } catch (error) {
    if (error.category === ErrorCategory.NETWORK) {
      // Fall back to batch upload
      return await analyzeBatch(file)
    }
    throw error
  }
}
```

### 7.3 User Error Messages

```typescript
// Map technical errors to user-friendly messages
const ERROR_MESSAGES = {
  NETWORK_TIMEOUT: {
    title: "Connection Timeout",
    message: "Server is taking longer than expected. Please try again.",
    suggestion: "Check your internet connection and retry."
  },
  AUDIO_NOT_SUPPORTED: {
    title: "Browser Not Supported",
    message: "Your browser doesn't support audio recording.",
    suggestion: "Use Chrome, Firefox, Safari, or Edge."
  },
  INVALID_AUDIO_FORMAT: {
    title: "Invalid Audio Format",
    message: "The audio file format is not supported.",
    suggestion: "Please use WAV, MP3, or WebM format."
  },
  SERVER_ERROR: {
    title: "Server Error",
    message: "The server encountered an error processing your request.",
    suggestion: "Please try again. Contact support if problem persists."
  },
}
```

---

## 8. State Synchronization

### 8.1 State Flow Diagram

```
User Action
    │
    ▼
┌─────────────────┐
│ Component Event │
└────────┬────────┘
         │
         ▼
┌──────────────────────────┐
│ Update Zustand Store     │     
│ (uiStore, analysisStore) │
└────────┬─────────────────┘
         │
         ▼
┌──────────────────────────┐
│ Make API Call            │
│ (REST or WebSocket)      │
└────────┬─────────────────┘
         │
         ▼
┌──────────────────────────┐
│ Receive Response         │
└────────┬─────────────────┘
         │
         ▼ Extract Data
┌──────────────────────────┐
│ Update Store Again       │
│ setCurrentAnalysis()     │
│ setAnalysisProgress()    │
└────────┬─────────────────┘
         │
         ▼
┌──────────────────────────┐
│ All Subscribed           │
│ Components Re-render     │
└──────────────────────────┘
```

### 8.2 Store Architecture

```typescript
// Analysis Store - Central state for analysis operations
interface AnalysisState {
  // Current analysis data
  currentAnalysis: AnalysisResult | null
  currentSessionId: string | null
  
  // Real-time streaming state
  isAnalyzing: boolean
  analysisProgress: number  // 0-100
  wordUpdates: WordUpdate[]  // Real-time updates
  
  // Historical data
  recentSessions: Session[]
  selectedSession: Session | null
  
  // UI state for analysis
  showingFeedback: boolean
  selectedErrorId: string | null
  
  // Actions
  setCurrentAnalysis: (analysis: AnalysisResult | null) => void
  setIsAnalyzing: (analyzing: boolean) => void
  addWordUpdate: (update: WordUpdate) => void
  setSelectedSession: (session: Session | null) => void
  clearAnalysis: () => void
}
```

### 8.3 Persistence Strategy

```typescript
// Persist analysis state to localStorage for offline support
export const AnalysisStore = create<AnalysisState>(
  persist(
    (set) => ({
      // ... store definition
    }),
    {
      name: 'analysis-store',
      storage: createJSONStorage(() => localStorage),
      partialize: (state) => ({
        // Only persist certain slices
        recentSessions: state.recentSessions,
        selectedSession: state.selectedSession,
      }),
    }
  )
)
```

---

## 9. Testing Integration Scenarios

### 9.1 End-to-End Test Flows

**Scenario 1: Basic Recording & Analysis**
```bash
# 1. Open frontend at http://localhost:5173
# 2. Check user is authenticated
# 3. Navigate to Recitation view
# 4. Verify:
#    - Surah/Ayah selectors populated
#    - Microphone permission granted
#    - Recording button enabled

# 5. Click "Start Recording"
# 6. Record 10 seconds of audio
# 7. Click "Stop Recording"
# 8. Verify:
#    - Waveform displayed
#    - Audio duration shown
#    - Submit button enabled

# 9. Click "Analyze"
# 10. Verify:
#     - Loading spinner shown
#     - Real-time word updates received
#     - Progress bar increments
#     - View switches to Feedback automatically

# 11. Verify feedback shows:
#     - Error list with severity colors
#     - Overall score displayed
#     - Tajweed explanations available
```

**Scenario 2: WebSocket Streaming**
```typescript
// Test real-time streaming performance
await page.goto('http://localhost:5173')
await page.click('[data-testid="start-recording"]')

// Monitor WebSocket messages
page.on('websocket', async (ws) => {
  ws.on('framesent', (frame) => {
    console.log('Sent:', frame.payload.length, 'bytes')
  })
  ws.on('framereceived', (frame) => {
    console.log('Received:', frame.payload.length, 'bytes')
  })
})

await page.waitForTimeout(5000)
await page.click('[data-testid="stop-recording"]')

// Assert received word_update and final_report messages
```

**Scenario 3: Error Handling**
```typescript
// Simulate network error during streaming
await page.context().setOffline(true)
await page.click('[data-testid="start-recording"]')
await page.waitForTimeout(2000)

// Should show reconnection message
expect(await page.textContent('.error-banner')).toContain('Reconnecting')

// Wait for auto-reconnect
await page.context().setOffline(false)
await page.waitForTimeout(2000)

// Should show connected and continue analysis
expect(await page.textContent('.connection-status')).toContain('Connected')
```

### 9.2 Integration Test Suite

```typescript
// tests/integration/streaming.test.ts
import { describe, it, expect, beforeEach, afterEach } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { RecitationView } from '@/components/views/RecitationView'
import { server } from './mocks/server'

describe('Audio Streaming Integration', () => {
  beforeEach(() => {
    server.listen()
  })

  afterEach(() => {
    server.close()
  })

  it('should stream audio chunks and receive real-time updates', async () => {
    render(<RecitationView />)
    
    // Start recording
    const startButton = screen.getByText('Start Recording')
    await userEvent.click(startButton)
    
    // Simulate recording
    await waitFor(() => {
      expect(screen.getByText('Recording...')).toBeInTheDocument()
    }, { timeout: 5000 })
    
    // Stop recording
    const stopButton = screen.getByText('Stop Recording')
    await userEvent.click(stopButton)
    
    // Should switch to feedback view with results
    await waitFor(() => {
      expect(screen.getByText(/Feedback & Corrections/i)).toBeInTheDocument()
    }, { timeout: 10000 })
    
    // Verify error list is displayed
    const errorList = screen.getByTestId('error-list')
    expect(errorList.children.length).toBeGreaterThan(0)
  })

  it('should handle WebSocket disconnection gracefully', async () => {
    server.use(
      ws.listener('/ws/stream', (client) => {
        client.close({ code: 1000, reason: 'Test close' })
      })
    )
    
    render(<RecitationView />)
    const button = screen.getByText('Start Recording')
    await userEvent.click(button)
    
    // Should show reconnection indication
    await waitFor(() => {
      expect(screen.getByText(/Reconnecting/i)).toBeInTheDocument()
    })
  })
})
```

---

## 10. Deployment Checklist

### 10.1 Pre-Deployment Verification

```bash
# Backend Checklist
□ All SP1-SP4 tests passing
  python -m pytest tests/ -v

□ API documentation complete
  python validate_api.py

□ Database migrations applied
  python scripts/init_db.py

□ Environment variables configured
  cat .env.production

□ Model checkpoint loaded
  python validate_inference.py

□ WebSocket tested
  python -c "from src.api.websocket import ...; print('✓')"

# Frontend Checklist
□ All unit tests passing
  npm run test

□ ESLint/Prettier validation
  npm run lint && npm run format

□ Build compiles without errors
  npm run build

□ Environment variables set
  cat .env.production

□ API endpoints are correct
  VITE_API_URL=https://api.tartel.app
  VITE_WS_URL=wss://api.tartel.app/ws/stream

□ TypeScript strict mode enabled
  "strict": true in tsconfig.json

□ No console errors in production build
  npm run build && npm run preview
```

### 10.2 Deployment Pipeline

```yaml
# .github/workflows/deploy.yml
name: Deploy Full Stack

on:
  push:
    branches: [main]

jobs:
  test-backend:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - uses: actions/setup-python@v4
        with:
          python-version: '3.12'
      - run: pip install -r requirements.txt
      - run: python -m pytest tests/
      - run: python validate_api.py

  test-frontend:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - uses: actions/setup-node@v3
        with:
          node-version: '18'
      - run: npm ci
      - run: npm run test
      - run: npm run build

  deploy-backend:
    needs: test-backend
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Deploy to production
        run: |
          # Deploy steps (Docker, K8s, Cloud provider, etc.)
          docker build -t tartel-backend .
          docker push registry.example.com/tartel-backend:latest

  deploy-frontend:
    needs: test-frontend
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - uses: actions/setup-node@v3
        with:
          node-version: '18'
      - run: npm ci
      - run: npm run build
      - name: Deploy to Vercel
        uses: vercel/action@master
        with:
          vercel-token: ${{ secrets.VERCEL_TOKEN }}
          production: true

  smoke-tests:
    needs: [deploy-backend, deploy-frontend]
    runs-on: ubuntu-latest
    steps:
      - name: Smoke test production API
        run: |
          curl -f https://api.tartel.app/health || exit 1
          curl -f https://tartel.app || exit 1
```

### 10.3 Production Configuration

**Backend (.env.production):**
```
ENVIRONMENT=production
DEBUG=false
ALLOWED_ORIGINS=https://tartel.app,https://www.tartel.app
DATABASE_URL=postgresql://user:pass@db.example.com/tartel
INFERENCE_MODEL_PATH=/models/tartel_checkpoint.pt
LOG_LEVEL=info
SENTRY_DSN=https://xxxxx@sentry.io/xxxxx
```

**Frontend (.env.production):**
```
VITE_API_URL=https://api.tartel.app
VITE_WS_URL=wss://api.tartel.app/ws/stream
VITE_APP_NAME=Tartel Quran
VITE_SENTRY_DSN=https://xxxxx@sentry.io/xxxxx
VITE_GA_ID=UA-XXXXX-X
```

### 10.4 Monitoring & Analytics

```typescript
// Frontend monitoring
import * as Sentry from '@sentry/react'
import { BrowserTracing } from '@sentry/tracing'

Sentry.init({
  dsn: import.meta.env.VITE_SENTRY_DSN,
  integrations: [
    new BrowserTracing({
      routingInstrumentation: Sentry.reactRouterV6Instrumentation(
        useLocation,
        useNavigationType,
        useEffect,
        useParams,
      ),
    }),
  ],
  tracesSampleRate: 0.1,
  release: import.meta.env.VITE_APP_VERSION,
})

// Backend monitoring
from sentry_sdk import init as sentry_init
from sentry_sdk.integrations.fastapi import FastApiIntegration
from sentry_sdk.integrations.sqlalchemy import SqlalchemyIntegration

sentry_init(
    dsn=os.getenv('SENTRY_DSN'),
    integrations=[
        FastApiIntegration(),
        SqlalchemyIntegration(),
    ],
    traces_sample_rate=0.1,
)
```

---

## Summary

This integration guide provides:

✅ **Complete architecture overview** - How all 5 sprints work together  
✅ **Detailed integration points** - Exact API contracts and WebSocket protocols  
✅ **Quick start instructions** - Get system running locally in 15 minutes  
✅ **Testing scenarios** - End-to-end flows and integration tests  
✅ **Deployment guide** - Production checklist and CI/CD pipeline  
✅ **Error handling strategies** - Graceful degradation and recovery  
✅ **State management patterns** - How frontend and backend sync data  

**Next Steps:**
1. Review this guide with the team
2. Set up development environment using Quick Start Guide
3. Run integration test scenarios
4. Begin SP5 implementation following the detailed roadmap in sp5-frontend-implementation-plan.md
5. Deploy to production following the deployment checklist

---

**Document Status:** ✅ Complete and Ready for Implementation  
**Last Updated:** April 20, 2026  
**Version:** 1.0

