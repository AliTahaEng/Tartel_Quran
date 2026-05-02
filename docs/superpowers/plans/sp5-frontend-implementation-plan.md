# SP5: Web Frontend Implementation Plan - Full Roadmap

**Date:** April 20, 2026  
**Version:** 1.0  
**Status:** Ready for Implementation  
**Scope:** Complete React web application for Tartel Quran system  
**Builds On:** SP1-SP4 (Backend API fully implemented)  

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [System Integration Architecture](#2-system-integration-architecture)
3. [Development Environment Setup](#3-development-environment-setup)
4. [Phase 1: Project Scaffolding & Architecture](#4-phase-1-project-scaffolding--architecture)
5. [Phase 2: Core Infrastructure](#5-phase-2-core-infrastructure)
6. [Phase 3: UI Component Library](#6-phase-3-ui-component-library)
7. [Phase 4: Feature Implementation](#7-phase-4-feature-implementation)
8. [Phase 5: Integration & Testing](#8-phase-5-integration--testing)
9. [Phase 6: Optimization & Deployment](#9-phase-6-optimization--deployment)
10. [Testing Strategy](#10-testing-strategy)
11. [Deployment Guide](#11-deployment-guide)
12. [Risk Mitigation](#12-risk-mitigation)

---

## 1. Executive Summary

This document provides a detailed implementation plan for SP5 (Web Frontend) of the Tartel Quran system. The frontend is a modern React web application that serves as the user-facing interface to the production-ready backend APIs (SP1-SP4).

### Key Objectives
- Build a responsive React web application with TypeScript
- Implement real-time audio streaming with WebSocket
- Create intuitive UI for Tajweed feedback visualization
- Integrate seamlessly with existing FastAPI backend (SP4)
- Ensure accessibility and Arabic RTL support
- Deliver production-ready deployable application

### Tech Stack
- **Frontend Framework:** React 18+ with TypeScript
- **Styling:** Tailwind CSS + CSS Modules for custom styling
- **State Management:** Zustand or Redux Toolkit
- **Real-time Communication:** WebSocket (native + fallback)
- **Audio Handling:** Web Audio API + WebRTC
- **HTTP Client:** Axios with interceptors
- **Testing:** Jest + React Testing Library
- **Build Tool:** Vite for fast development
- **Internationalization:** i18next (Arabic/English)
- **Form Management:** React Hook Form + Zod validation
- **Charting:** Recharts for statistics visualization
- **RTL Support:** react-rtl-detect + RTL CSS

### Deliverables
- Production-ready React SPA with TypeScript
- Real-time audio streaming interface
- Comprehensive Tajweed feedback visualization
- User progress tracking dashboard
- Practice mode with interactive feedback
- Settings and preferences management
- Responsive design (desktop, tablet, mobile)
- Complete documentation and deployment guide

### Timeline
- **Phase 1:** 2 weeks (Setup + Architecture)
- **Phase 2:** 2 weeks (Core Infrastructure)
- **Phase 3:** 2 weeks (UI Components)
- **Phase 4:** 3 weeks (Feature Implementation)
- **Phase 5:** 1 week (Integration & Testing)
- **Phase 6:** 1 week (Optimization & Deployment)
- **Total:** 11 weeks

---

## 2. System Integration Architecture

### 2.1 Interaction Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                   React Web Application                     │
│                    (SP5 - Frontend)                         │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌─────────────────┐         ┌──────────────────────┐      │
│  │  Audio Input    │         │  API Communication  │      │
│  │  - Microphone   │────────▶│  - REST Client      │      │
│  │  - File Upload  │         │  - WebSocket Client │      │
│  └─────────────────┘         └──────┬───────────────┘      │
│                                      │                       │
│  ┌─────────────────┐         ┌──────▼───────────────┐      │
│  │  State Management           │  Caching Layer      │      │
│  │  - User data   │           │  - Offline support  │      │
│  │  - UI state    │           │  - Local storage    │      │
│  │  - Cache       │           │  - Session mgmt     │      │
│  └─────────────────┘           └──────┬───────────────┘      │
│                                       │                       │
│  ┌────────────────────────────────────▼──────────┐          │
│  │          FastAPI Backend (SP4)                 │          │
│  │  ┌──────────────────┐  ┌────────────────────┐ │          │
│  │  │  REST Endpoints  │  │  WebSocket Stream  │ │          │
│  │  │  - Analyze       │  │  - Real-time data  │ │          │
│  │  │  - History       │  │  - Bidirectional   │ │          │
│  │  │  - Statistics    │  │  - Concurrent      │ │          │
│  │  └──────────────────┘  └────────────────────┘ │          │
│  │  ┌──────────────────┐  ┌────────────────────┐ │          │
│  │  │  Inference Engine│  │  Database Layer    │ │          │
│  │  │  (SP3)           │  │  (SQLite)          │ │          │
│  │  └──────────────────┘  └────────────────────┘ │          │
│  └───────────────────────────────────────────────┘          │
│                                                               │
│  ┌─────────────────┐         ┌──────────────────────┐      │
│  │  UI Components  │         │  Utility Modules    │      │
│  │  - Views        │         │  - Audio utils      │      │
│  │  - Layouts      │         │  - Math/formatting  │      │
│  │  - Dialogs      │         │  - Constants        │      │
│  └─────────────────┘         └──────────────────────┘      │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 Data Flow Architecture

```
User Records Audio
        │
        ▼
┌─────────────────────┐
│ Audio Preprocessing │ (VAD, normalization)
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Chunk Audio into   │ (80ms chunks, 40ms overlap)
│  Real-time Chunks   │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────────────────────────────┐
│ WebSocket Stream to SP4 Backend             │
│ POST /ws/stream with audio_chunk messages   │
└──────────┬──────────────────────────────────┘
           │
           ▼
┌────────────────────────────┐
│ SP3 Inference Engine       │
│ - Encode audio             │
│ - Decode phonemes          │
│ - Extract Sifat features   │
└──────────┬─────────────────┘
           │
           ▼
┌────────────────────────────┐
│ Analysis Pipeline          │
│ - Error detection          │
│ - Tajweed rule verification│
│ - Severity classification  │
└──────────┬─────────────────┘
           │
           ▼
┌────────────────────────────┐
│ Send Real-time Updates via │
│ WebSocket to Frontend      │
│ - word_update messages     │
│ - partial results          │
└──────────┬─────────────────┘
           │
           ▼
┌────────────────────────────┐
│ Update React Component     │
│ - Color code words         │
│ - Show live feedback       │
│ - Update progress bar      │
└──────────┬─────────────────┘
           │
           ▼
┌────────────────────────────┐
│ Final Report              │
│ - final_report message     │
│ - Complete error analysis  │
└────────────────────────────┘
```

### 2.3 API Integration Points

**Base URL:** http://localhost:8000 (development) or https://api.tartel.app (production)

#### REST Endpoints Used:

```typescript
// Health and Status
GET /health
GET /api/v1/status

// Audio Analysis (File Upload)
POST /api/v1/analyze
  Request: FormData with audio file + user_id + surah + ayah
  Response: { analysis_id, status, errors, summary }

// User History
GET /api/v1/history/{user_id}?limit=50&offset=0
  Response: { sessions: [...], total_count, next_offset }

// User Statistics
GET /api/v1/statistics/{user_id}
  Response: { total_sessions, avg_score, error_distribution, trends }

// Session Details
GET /api/v1/history/{user_id}/{session_id}
  Response: { session_details, full_error_report }

// Delete Session
DELETE /api/v1/history/{user_id}/{session_id}
  Response: { success, message }
```

#### WebSocket Endpoint:

```typescript
// Real-time Streaming
WS /ws/stream

// Client → Server Messages:
interface AudioChunkMessage {
  type: 'audio_chunk';
  data: string; // base64 encoded PCM audio (80ms chunk)
  user_id: string;
  timestamp: number;
}

interface StreamStartMessage {
  type: 'stream_start';
  user_id: string;
  surah: number;
  ayah: number;
}

interface StreamEndMessage {
  type: 'stream_end';
  user_id: string;
}

// Server → Client Messages:
interface WordUpdateMessage {
  type: 'word_update';
  word_idx: number;
  word_text: string;
  status: 'correct' | 'error';
  error?: string;
  severity?: 'low' | 'medium' | 'high';
}

interface PartialResultMessage {
  type: 'partial_result';
  phoneme_idx: number;
  phoneme: string;
  confidence: number;
}

interface FinalReportMessage {
  type: 'final_report';
  total_words: number;
  errors_found: number;
  error_details: ErrorDetail[];
  overall_score: number;
}
```

---

## 3. Development Environment Setup

### 3.1 Prerequisites

- Node.js 18+ with npm/yarn/pnpm
- Git for version control
- A running SP4 backend (localhost:8000)
- Modern browser with WebRTC support

### 3.2 Initial Project Setup

```bash
# Create React app with Vite
npm create vite@latest tartel-quran-frontend -- --template react-ts

# Navigate to project
cd tartel-quran-frontend

# Install dependencies
npm install

# Install additional packages (all details in section 4.1)
npm install -D tailwindcss postcss autoprefixer
npm install axios zustand react-hot-toast
npm install i18next react-i18next
npm install recharts react-hook-form zod
# ... more packages as detailed below
```

### 3.3 Project Structure

```
tartel-quran-frontend/
├── public/
│   ├── fonts/
│   │   ├── NotoNaskh-Regular.woff2
│   │   └── DroidArabicKufi.woff2
│   ├── icons/
│   └── index.html
├── src/
│   ├── api/
│   │   ├── client.ts
│   │   ├── endpoints.ts
│   │   ├── websocket.ts
│   │   └── types.ts
│   ├── components/
│   │   ├── audio/
│   │   │   ├── AudioRecorder.tsx
│   │   │   ├── WaveformVisualizer.tsx
│   │   │   └── AudioPlayer.tsx
│   │   ├── common/
│   │   │   ├── Header.tsx
│   │   │   ├── Sidebar.tsx
│   │   │   ├── LanguageSelector.tsx
│   │   │   └── LoadingSpinner.tsx
│   │   ├── feedback/
│   │   │   ├── ErrorList.tsx
│   │   │   ├── MakhrajDiagram.tsx
│   │   │   ├── TajweedExplanation.tsx
│   │   │   └── ComparisonPanel.tsx
│   │   ├── practice/
│   │   │   ├── PracticeMode.tsx
│   │   │   └── IsolatedWordLoop.tsx
│   │   └── views/
│   │       ├── RecitationView.tsx
│   │       ├── FeedbackView.tsx
│   │       ├── ProgressDashboard.tsx
│   │       └── SettingsPanel.tsx
│   ├── hooks/
│   │   ├── useAPI.ts
│   │   ├── useWebSocket.ts
│   │   ├── useAudioRecording.ts
│   │   ├── useArabicText.ts
│   │   └── useLocalStorage.ts
│   ├── store/
│   │   ├── authStore.ts
│   │   ├── uiStore.ts
│   │   ├── analysisStore.ts
│   │   └── settingsStore.ts
│   ├── utils/
│   │   ├── audioProcessing.ts
│   │   ├── formatting.ts
│   │   ├── validation.ts
│   │   ├── constants.ts
│   │   └── logger.ts
│   ├── types/
│   │   ├── api.ts
│   │   ├── audio.ts
│   │   └── analysis.ts
│   ├── locales/
│   │   ├── ar.json
│   │   └── en.json
│   ├── styles/
│   │   ├── globals.css
│   │   ├── tailwind.css
│   │   ├── rtl.css
│   │   └── arabic-fonts.css
│   ├── App.tsx
│   ├── App.css
│   ├── main.tsx
│   └── vite-env.d.ts
├── tests/
│   ├── unit/
│   ├── integration/
│   └── e2e/
├── .env.example
├── .env.development
├── .env.production
├── vite.config.ts
├── tsconfig.json
├── package.json
├── tailwind.config.js
├── postcss.config.js
└── README.md
```

---

## 4. Phase 1: Project Scaffolding & Architecture (Weeks 1-2)

### 4.1 Week 1: Initialize Project & Dependencies

#### Tasks:

**4.1.1 Create React + Vite Project**
```bash
npm create vite@latest tartel-quran-frontend -- --template react-ts
cd tartel-quran-frontend
npm install
```

**4.1.2 Install Core Dependencies**

```json
{
  "dependencies": {
    "react": "^18.2.0",
    "react-dom": "^18.2.0",
    "typescript": "^5.0.0",
    "axios": "^1.6.0",
    "zustand": "^4.4.0",
    "react-hot-toast": "^2.4.0",
    "i18next": "^23.0.0",
    "react-i18next": "^13.0.0",
    "recharts": "^2.10.0",
    "react-hook-form": "^7.48.0",
    "zod": "^3.22.0",
    "@hookform/resolvers": "^3.3.0",
    "clsx": "^2.0.0",
    "tailwind-merge": "^2.2.0",
    "date-fns": "^2.30.0"
  },
  "devDependencies": {
    "@vitejs/plugin-react": "^4.0.0",
    "vite": "^5.0.0",
    "tailwindcss": "^3.3.0",
    "postcss": "^8.4.0",
    "autoprefixer": "^10.4.0",
    "@types/react": "^18.2.0",
    "@types/react-dom": "^18.2.0",
    "typescript": "^5.0.0",
    "@typescript-eslint/eslint-plugin": "^6.10.0",
    "@typescript-eslint/parser": "^6.10.0",
    "eslint": "^8.53.0",
    "eslint-config-react-app": "^7.0.0",
    "prettier": "^3.1.0",
    "jest": "^29.7.0",
    "@testing-library/react": "^14.0.0",
    "@testing-library/jest-dom": "^6.1.0",
    "vitest": "^1.0.0"
  }
}
```

**4.1.3 Setup Build Configuration**

Create `vite.config.ts`:
```typescript
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import path from 'path'

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
  server: {
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, '/api'),
      },
      '/ws': {
        target: 'ws://localhost:8000',
        ws: true,
      },
    },
  },
  build: {
    outDir: 'dist',
    sourcemap: true,
  },
})
```

Create `tsconfig.json`:
```json
{
  "compilerOptions": {
    "target": "ES2020",
    "useDefineForClassFields": true,
    "lib": ["ES2020", "DOM", "DOM.Iterable"],
    "module": "ESNext",
    "skipLibCheck": true,
    "esModuleInterop": true,
    "allowSyntheticDefaultImports": true,
    "strict": true,
    "noImplicitAny": true,
    "strictNullChecks": true,
    "strictFunctionTypes": true,
    "noImplicitThis": true,
    "alwaysStrict": true,
    "noUnusedLocals": true,
    "noUnusedParameters": true,
    "noImplicitReturns": true,
    "forceConsistentCasingInFileNames": true,
    "resolveJsonModule": true,
    "declaration": true,
    "declarationMap": true,
    "sourceMap": true,
    "moduleResolution": "bundler",
    "allowImportingTsExtensions": true,
    "baseUrl": ".",
    "paths": {
      "@/*": ["./src/*"]
    }
  },
  "include": ["src"],
  "references": [{ "path": "./tsconfig.node.json" }]
}
```

**4.1.4 Setup Tailwind CSS**

Create `tailwind.config.js`:
```javascript
/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        primary: {
          50: '#f0f9ff',
          500: '#0ea5e9',
          900: '#0c4a6e',
        },
        error: {
          50: '#fef2f2',
          500: '#ef4444',
          900: '#7f1d1d',
        },
        success: {
          50: '#f0fdf4',
          500: '#22c55e',
          900: '#15803d',
        },
        accent: {
          50: '#f5f3ff',
          500: '#a855f7',
          900: '#581c87',
        },
      },
      fontFamily: {
        naskh: ['Noto Naskh Arabic', 'serif'],
        kufi: ['Droid Arabic Kufi', 'sans-serif'],
        sans: ['Inter', 'sans-serif'],
      },
      direction: ['rtl'],
    },
  },
  plugins: [
    require('@tailwindcss/typography'),
  ],
}
```

Create `postcss.config.js`:
```javascript
export default {
  plugins: {
    tailwindcss: {},
    autoprefixer: {},
  },
}
```

**4.1.5 Setup ESLint & Prettier**

Create `.eslintrc.json`:
```json
{
  "extends": [
    "react-app",
    "react-app/jest"
  ],
  "rules": {
    "no-console": "warn",
    "@typescript-eslint/no-unused-vars": "warn"
  }
}
```

Create `.prettierrc.json`:
```json
{
  "semi": true,
  "trailingComma": "es5",
  "singleQuote": true,
  "printWidth": 100,
  "useTabs": false,
  "tabWidth": 2
}
```

### 4.2 Week 2: Architecture Setup & Core Utilities

#### 4.2.1 Create Base Type Definitions

Create `src/types/api.ts`:
```typescript
// API Response Types
export interface ApiResponse<T> {
  success: boolean;
  data?: T;
  error?: string;
  timestamp: number;
}

export interface User {
  id: string;
  username: string;
  email?: string;
  createdAt: string;
}

export interface Session {
  id: string;
  userId: string;
  surah: number;
  ayah: number;
  startedAt: string;
  completedAt?: string;
  totalErrors: number;
  lahnJaliyyCount: number;
  lahnKhafiyyCount: number;
  overallScore: number;
}

export interface RecitationError {
  id: string;
  sessionId: string;
  wordIdx: number;
  phonemePos: number;
  predictedPhoneme: string;
  expectedPhoneme: string;
  ruleName: string;
  severity: 'low' | 'medium' | 'high';
  confidence: number;
  suggestion?: string;
}

export interface AnalysisResult {
  analysisId: string;
  status: 'processing' | 'completed' | 'failed';
  totalWords: number;
  errorsFound: number;
  errorDetails: RecitationError[];
  overallScore: number;
  timestamp: number;
}

export interface UserStatistics {
  totalSessions: number;
  averageScore: number;
  totalHoursLogged: number;
  errorDistribution: Record<string, number>;
  trends: {
    date: string;
    score: number;
  }[];
}
```

Create `src/types/audio.ts`:
```typescript
export interface AudioConfig {
  sampleRate: 16000;
  channelCount: 1;
  bitDepth: 16;
  encoding: 'linear';
}

export interface AudioChunk {
  data: Float32Array;
  timestamp: number;
  duration: number;
}

export interface AudioStream {
  stream: MediaStream;
  context: AudioContext;
  processor: ScriptProcessorNode;
}

export interface WaveformData {
  frequency: Uint8Array;
  waveform: Uint8Array;
  volume: number;
}

export interface RecordingState {
  isRecording: boolean;
  isPaused: boolean;
  duration: number;
  audioData: Float32Array[];
}
```

Create `src/types/analysis.ts`:
```typescript
export interface TajweedRule {
  id: string;
  name: string;
  category: string;
  arabicName: string;
  description: string;
  examples: string[];
}

export interface MakhrajPoint {
  id: string;
  name: string;
  x: number;
  y: number;
  label: string;
  images?: string[];
}

export interface ErrorCategory {
  name: string;
  count: number;
  severity: 'low' | 'medium' | 'high';
  examples: string[];
}

export interface AnalysisMetric {
  date: string;
  score: number;
  errorCount: number;
  rulesViolated: string[];
}
```

#### 4.2.2 Setup API Client Layer

Create `src/api/types.ts`:
```typescript
// Reexport from types directory
export * from '@/types/api'
export * from '@/types/audio'
export * from '@/types/analysis'

// WebSocket message types
export interface WebSocketMessage {
  type: string;
  timestamp: number;
  [key: string]: any;
}

export interface AudioChunkMessage extends WebSocketMessage {
  type: 'audio_chunk';
  data: string; // base64
  userId: string;
}

export interface WordUpdateMessage extends WebSocketMessage {
  type: 'word_update';
  wordIdx: number;
  wordText: string;
  status: 'correct' | 'error';
  error?: string;
  severity?: 'low' | 'medium' | 'high';
}

export interface FinalReportMessage extends WebSocketMessage {
  type: 'final_report';
  totalWords: number;
  errorsFound: number;
  errorDetails: RecitationError[];
  overallScore: number;
}
```

Create `src/api/client.ts`:
```typescript
import axios, { AxiosInstance, AxiosError } from 'axios'
import { ApiResponse } from './types'

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'

// Create Axios instance
const apiClient: AxiosInstance = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json',
  },
})

// Request interceptor
apiClient.interceptors.request.use((config) => {
  const token = localStorage.getItem('authToken')
  if (token && config.headers) {
    config.headers.Authorization = `Bearer ${token}`
  }
  return config
})

// Response interceptor
apiClient.interceptors.response.use(
  (response) => response,
  (error: AxiosError) => {
    if (error.response?.status === 401) {
      // Handle unauthorized - redirect to login
      localStorage.removeItem('authToken')
      window.location.href = '/login'
    }
    return Promise.reject(error)
  }
)

// Generic request wrapper
export async function apiRequest<T>(
  method: 'GET' | 'POST' | 'PUT' | 'DELETE',
  endpoint: string,
  data?: any
): Promise<T> {
  try {
    const response = await apiClient({
      method,
      url: endpoint,
      data,
    })
    return response.data as T
  } catch (error) {
    throw error
  }
}

export default apiClient
```

Create `src/api/endpoints.ts`:
```typescript
import apiClient, { apiRequest } from './client'
import {
  AnalysisResult,
  Session,
  UserStatistics,
  RecitationError,
} from './types'

// Health and Status
export const healthCheck = () => apiRequest<{ status: string }>('GET', '/health')

export const getStatus = () =>
  apiRequest<{ status: string; version: string }>('GET', '/api/v1/status')

// Analysis Endpoints
export const analyzeAudio = async (
  file: File,
  userId: string,
  surah: number,
  ayah: number
): Promise<AnalysisResult> => {
  const formData = new FormData()
  formData.append('file', file)
  formData.append('user_id', userId)
  formData.append('surah', surah.toString())
  formData.append('ayah', ayah.toString())

  const response = await apiClient.post('/api/v1/analyze', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })
  return response.data
}

// History Endpoints
export const getUserHistory = async (
  userId: string,
  limit: number = 50,
  offset: number = 0
): Promise<{ sessions: Session[]; totalCount: number; nextOffset: number }> => {
  return apiRequest(
    'GET',
    `/api/v1/history/${userId}?limit=${limit}&offset=${offset}`
  )
}

export const getSessionDetails = async (
  userId: string,
  sessionId: string
): Promise<{
  session: Session;
  errorDetails: RecitationError[];
}> => {
  return apiRequest('GET', `/api/v1/history/${userId}/${sessionId}`)
}

export const deleteSession = async (
  userId: string,
  sessionId: string
): Promise<{ success: boolean; message: string }> => {
  return apiRequest('DELETE', `/api/v1/history/${userId}/${sessionId}`)
}

// Statistics Endpoints
export const getUserStatistics = async (userId: string): Promise<UserStatistics> => {
  return apiRequest('GET', `/api/v1/statistics/${userId}`)
}

export default {
  healthCheck,
  getStatus,
  analyzeAudio,
  getUserHistory,
  getSessionDetails,
  deleteSession,
  getUserStatistics,
}
```

Create `src/api/websocket.ts`:
```typescript
import { AudioChunkMessage, WordUpdateMessage, FinalReportMessage } from './types'

type MessageHandler = (message: any) => void
type MessageHandlers = Record<string, MessageHandler[]>

export class WebSocketClient {
  private ws: WebSocket | null = null
  private url: string
  private handlers: MessageHandlers = {}
  private reconnectAttempts = 0
  private maxReconnectAttempts = 5
  private reconnectDelay = 1000

  constructor(url?: string) {
    this.url =
      url || import.meta.env.VITE_WS_URL || 'ws://localhost:8000/ws/stream'
  }

  connect(): Promise<void> {
    return new Promise((resolve, reject) => {
      try {
        this.ws = new WebSocket(this.url)

        this.ws.onopen = () => {
          console.log('[WebSocket] Connected')
          this.reconnectAttempts = 0
          resolve()
        }

        this.ws.onmessage = (event) => {
          try {
            const message = JSON.parse(event.data)
            this.emit(message.type, message)
          } catch (error) {
            console.error('[WebSocket] Failed to parse message', error)
          }
        }

        this.ws.onerror = (error) => {
          console.error('[WebSocket] Error', error)
          reject(error)
        }

        this.ws.onclose = () => {
          console.log('[WebSocket] Disconnected')
          this.attemptReconnect()
        }
      } catch (error) {
        reject(error)
      }
    })
  }

  private attemptReconnect(): void {
    if (this.reconnectAttempts < this.maxReconnectAttempts) {
      this.reconnectAttempts++
      const delay = this.reconnectDelay * Math.pow(2, this.reconnectAttempts - 1)
      console.log(`[WebSocket] Reconnecting in ${delay}ms...`)
      setTimeout(() => this.connect().catch(console.error), delay)
    }
  }

  send(message: any): void {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(message))
    } else {
      console.error('[WebSocket] Connection is not open')
    }
  }

  on(type: string, handler: MessageHandler): void {
    if (!this.handlers[type]) {
      this.handlers[type] = []
    }
    this.handlers[type].push(handler)
  }

  off(type: string, handler: MessageHandler): void {
    if (this.handlers[type]) {
      this.handlers[type] = this.handlers[type].filter((h) => h !== handler)
    }
  }

  private emit(type: string, message: any): void {
    if (this.handlers[type]) {
      this.handlers[type].forEach((handler) => handler(message))
    }
  }

  disconnect(): void {
    if (this.ws) {
      this.ws.close()
      this.ws = null
    }
    this.handlers = {}
  }

  isConnected(): boolean {
    return this.ws?.readyState === WebSocket.OPEN
  }

  sendAudioChunk(data: string, userId: string): void {
    const message: AudioChunkMessage = {
      type: 'audio_chunk',
      data,
      userId,
      timestamp: Date.now(),
    }
    this.send(message)
  }

  onWordUpdate(handler: (msg: WordUpdateMessage) => void): void {
    this.on('word_update', handler)
  }

  onFinalReport(handler: (msg: FinalReportMessage) => void): void {
    this.on('final_report', handler)
  }
}

// Singleton instance
let wsInstance: WebSocketClient | null = null

export function getWebSocketClient(): WebSocketClient {
  if (!wsInstance) {
    wsInstance = new WebSocketClient()
  }
  return wsInstance
}
```

#### 4.2.3 Setup State Management

Create `src/store/authStore.ts`:
```typescript
import { create } from 'zustand'
import { subscribeWithSelector } from 'zustand/middleware'

interface AuthState {
  userId: string | null
  username: string | null
  isAuthenticated: boolean
  login: (userId: string, username: string) => void
  logout: () => void
  setUserId: (id: string) => void
}

export const useAuthStore = create<AuthState>()(
  subscribeWithSelector((set) => ({
    userId: localStorage.getItem('userId'),
    username: localStorage.getItem('username'),
    isAuthenticated: !!localStorage.getItem('userId'),

    login: (userId: string, username: string) => {
      localStorage.setItem('userId', userId)
      localStorage.setItem('username', username)
      set({ userId, username, isAuthenticated: true })
    },

    logout: () => {
      localStorage.removeItem('userId')
      localStorage.removeItem('username')
      localStorage.removeItem('authToken')
      set({ userId: null, username: null, isAuthenticated: false })
    },

    setUserId: (id: string) => {
      localStorage.setItem('userId', id)
      set({ userId: id, isAuthenticated: true })
    },
  }))
)
```

Create `src/store/uiStore.ts`:
```typescript
import { create } from 'zustand'

interface UIState {
  sidebarOpen: boolean
  isDarkMode: boolean
  currentView: 'recitation' | 'feedback' | 'dashboard' | 'practice' | 'settings'
  isLoading: boolean
  errorMessage: string | null
  successMessage: string | null
  language: 'ar' | 'en'

  setSidebarOpen: (open: boolean) => void
  setDarkMode: (dark: boolean) => void
  setCurrentView: (view: any) => void
  setLoading: (loading: boolean) => void
  setErrorMessage: (message: string | null) => void
  setSuccessMessage: (message: string | null) => void
  setLanguage: (lang: 'ar' | 'en') => void
}

export const useUIStore = create<UIState>((set) => ({
  sidebarOpen: true,
  isDarkMode: false,
  currentView: 'recitation',
  isLoading: false,
  errorMessage: null,
  successMessage: null,
  language: ('ar' as const) || (localStorage.getItem('language') as 'ar' | 'en'),

  setSidebarOpen: (open) => set({ sidebarOpen: open }),
  setDarkMode: (dark) => set({ isDarkMode: dark }),
  setCurrentView: (view) => set({ currentView: view }),
  setLoading: (loading) => set({ isLoading: loading }),
  setErrorMessage: (message) => set({ errorMessage: message }),
  setSuccessMessage: (message) => set({ successMessage: message }),
  setLanguage: (lang) => {
    localStorage.setItem('language', lang)
    set({ language: lang })
  },
}))
```

Create `src/store/analysisStore.ts`:
```typescript
import { create } from 'zustand'
import { AnalysisResult, Session } from '@/types/api'

interface AnalysisState {
  currentAnalysis: AnalysisResult | null
  recentSessions: Session[]
  isAnalyzing: boolean
  analysisProgress: number

  setCurrentAnalysis: (analysis: AnalysisResult | null) => void
  setRecentSessions: (sessions: Session[]) => void
  setIsAnalyzing: (analyzing: boolean) => void
  setAnalysisProgress: (progress: number) => void
  clearAnalysis: () => void
}

export const useAnalysisStore = create<AnalysisState>((set) => ({
  currentAnalysis: null,
  recentSessions: [],
  isAnalyzing: false,
  analysisProgress: 0,

  setCurrentAnalysis: (analysis) => set({ currentAnalysis: analysis }),
  setRecentSessions: (sessions) => set({ recentSessions: sessions }),
  setIsAnalyzing: (analyzing) => set({ isAnalyzing: analyzing }),
  setAnalysisProgress: (progress) => set({ analysisProgress: progress }),
  clearAnalysis: () =>
    set({ currentAnalysis: null, analysisProgress: 0, isAnalyzing: false }),
}))
```

#### 4.2.4 Create Core Hooks

Create `src/hooks/useAPI.ts`:
```typescript
import { useState, useCallback } from 'react'
import { AxiosError } from 'axios'

interface UseAPIOptions {
  onSuccess?: (data: any) => void
  onError?: (error: AxiosError) => void
}

export function useAPI<T>(
  apiCall: (...args: any[]) => Promise<T>,
  options: UseAPIOptions = {}
) {
  const [data, setData] = useState<T | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<AxiosError | null>(null)

  const execute = useCallback(
    async (...args: any[]) => {
      try {
        setLoading(true)
        setError(null)
        const result = await apiCall(...args)
        setData(result)
        options.onSuccess?.(result)
        return result
      } catch (err) {
        const axiosError = err as AxiosError
        setError(axiosError)
        options.onError?.(axiosError)
        throw err
      } finally {
        setLoading(false)
      }
    },
    [apiCall, options]
  )

  return { data, loading, error, execute }
}
```

Create `src/hooks/useWebSocket.ts`:
```typescript
import { useEffect, useCallback, useRef } from 'react'
import { getWebSocketClient, WebSocketClient } from '@/api/websocket'
import { WordUpdateMessage, FinalReportMessage } from '@/api/types'

interface UseWebSocketOptions {
  onWordUpdate?: (message: WordUpdateMessage) => void
  onFinalReport?: (message: FinalReportMessage) => void
  onError?: (error: any) => void
}

export function useWebSocket(options: UseWebSocketOptions = {}) {
  const wsRef = useRef<WebSocketClient | null>(null)
  const connectedRef = useRef(false)

  useEffect(() => {
    const ws = getWebSocketClient()
    wsRef.current = ws

    if (!connectedRef.current) {
      ws.connect()
        .then(() => {
          connectedRef.current = true
          if (options.onWordUpdate) ws.onWordUpdate(options.onWordUpdate)
          if (options.onFinalReport) ws.onFinalReport(options.onFinalReport)
        })
        .catch((error) => {
          options.onError?.(error)
        })
    }

    return () => {
      // Don't disconnect on unmount - keep connection alive
    }
  }, [options])

  const sendAudioChunk = useCallback((data: string, userId: string) => {
    wsRef.current?.sendAudioChunk(data, userId)
  }, [])

  const isConnected = useCallback(() => {
    return wsRef.current?.isConnected() ?? false
  }, [])

  return { sendAudioChunk, isConnected }
}
```

Create `src/hooks/useAudioRecording.ts`:
```typescript
import { useState, useRef, useCallback } from 'react'
import { AudioConfig, RecordingState } from '@/types/audio'

const AUDIO_CONFIG: AudioConfig = {
  sampleRate: 16000,
  channelCount: 1,
  bitDepth: 16,
  encoding: 'linear',
}

export function useAudioRecording() {
  const [state, setState] = useState<RecordingState>({
    isRecording: false,
    isPaused: false,
    duration: 0,
    audioData: [],
  })

  const mediaRecorderRef = useRef<MediaRecorder | null>(null)
  const audioContextRef = useRef<AudioContext | null>(null)
  const durationIntervalRef = useRef<NodeJS.Timeout | null>(null)

  const startRecording = useCallback(async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          sampleRate: AUDIO_CONFIG.sampleRate,
          channelCount: AUDIO_CONFIG.channelCount,
          echoCancellation: true,
          noiseSuppression: true,
        },
      })

      audioContextRef.current = new (window.AudioContext ||
        (window as any).webkitAudioContext)({
        sampleRate: AUDIO_CONFIG.sampleRate,
      })

      const mediaRecorder = new MediaRecorder(stream, {
        mimeType: 'audio/webm',
      })
      mediaRecorderRef.current = mediaRecorder
      const audioChunks: Blob[] = []

      mediaRecorder.ondataavailable = (event) => {
        audioChunks.push(event.data)
      }

      mediaRecorder.onstop = async () => {
        const blob = new Blob(audioChunks, { type: 'audio/webm' })
        const arrayBuffer = await blob.arrayBuffer()
        const audioData = new Float32Array(arrayBuffer.byteLength / 4)
        setState((prev) => ({
          ...prev,
          audioData: [audioData],
        }))
      }

      mediaRecorder.start()
      setState((prev) => ({
        ...prev,
        isRecording: true,
        isPaused: false,
        duration: 0,
      }))

      // Track duration
      durationIntervalRef.current = setInterval(() => {
        setState((prev) => ({
          ...prev,
          duration: prev.duration + 100,
        }))
      }, 100)
    } catch (error) {
      console.error('Failed to start recording:', error)
    }
  }, [])

  const stopRecording = useCallback(() => {
    if (mediaRecorderRef.current && state.isRecording) {
      mediaRecorderRef.current.stop()
      mediaRecorderRef.current.stream.getTracks().forEach((track) => track.stop())
      if (durationIntervalRef.current) {
        clearInterval(durationIntervalRef.current)
      }
      setState((prev) => ({
        ...prev,
        isRecording: false,
      }))
    }
  }, [state.isRecording])

  const pauseRecording = useCallback(() => {
    if (mediaRecorderRef.current && state.isRecording) {
      mediaRecorderRef.current.pause()
      setState((prev) => ({
        ...prev,
        isPaused: true,
      }))
    }
  }, [state.isRecording])

  const resumeRecording = useCallback(() => {
    if (mediaRecorderRef.current && state.isPaused) {
      mediaRecorderRef.current.resume()
      setState((prev) => ({
        ...prev,
        isPaused: false,
      }))
    }
  }, [state.isPaused])

  const resetRecording = useCallback(() => {
    setState({
      isRecording: false,
      isPaused: false,
      duration: 0,
      audioData: [],
    })
  }, [])

  return {
    ...state,
    startRecording,
    stopRecording,
    pauseRecording,
    resumeRecording,
    resetRecording,
    config: AUDIO_CONFIG,
  }
}
```

#### 4.2.5 Localization Setup

Create `src/locales/ en.json`:
```json
{
  "common": {
    "save": "Save",
    "cancel": "Cancel",
    "delete": "Delete",
    "logout": "Logout",
    "loading": "Loading...",
    "error": "Error",
    "success": "Success"
  },
  "nav": {
    "recitation": "Recitation",
    "feedback": "Feedback",
    "dashboard": "Dashboard",
    "practice": "Practice",
    "settings": "Settings"
  },
  "recitation": {
    "title": "Quran Recitation",
    "selectSurah": "Select Surah",
    "selectAyah": "Select Ayah",
    "startRecording": "Start Recording",
    "stopRecording": "Stop Recording",
    "pauseRecording": "Pause",
    "resumeRecording": "Resume"
  },
  "feedback": {
    "title": "Feedback & Corrections",
    "errors": "Errors Found",
    "noErrors": "Excellent! No errors detected.",
    "errorList": "Error List"
  },
  "dashboard": {
    "title": "Progress Dashboard",
    "statistics": "Statistics",
    "trends": "Trends"
  },
  "practice": {
    "title": "Practice Mode",
    "isolatedPractice": "Practice Individual Words"
  },
  "settings": {
    "title": "Settings",
    "language": "Language",
    "theme": "Theme",
    "audioSettings": "Audio Settings"
  }
}
```

Create `src/locales/ar.json`:
```json
{
  "common": {
    "save": "حفظ",
    "cancel": "إلغاء",
    "delete": "حذف",
    "logout": "تسجيل الخروج",
    "loading": "جاري التحميل...",
    "error": "خطأ",
    "success": "نجح"
  },
  "nav": {
    "recitation": "التلاوة",
    "feedback": "التعليقات",
    "dashboard": "لوحة التحكم",
    "practice": "التمرين",
    "settings": "الإعدادات"
  },
  "recitation": {
    "title": "تلاوة القرآن الكريم",
    "selectSurah": "اختر السورة",
    "selectAyah": "اختر الآية",
    "startRecording": "ابدأ التسجيل",
    "stopRecording": "إيقاف التسجيل",
    "pauseRecording": "إيقاف مؤقت",
    "resumeRecording": "استئناف"
  },
  "feedback": {
    "title": "التعليقات والتصحيحات",
    "errors": "الأخطاء المكتشفة",
    "noErrors": "ممتاز! لم يتم العثور على أخطاء.",
    "errorList": "قائمة الأخطاء"
  },
  "dashboard": {
    "title": "لوحة تقدمك",
    "statistics": "الإحصائيات",
    "trends": "الاتجاهات"
  },
  "practice": {
    "title": "وضع التمرين",
    "isolatedPractice": "تمرين الكلمات الفردية"
  },
  "settings": {
    "title": "الإعدادات",
    "language": "اللغة",
    "theme": "المظهر",
    "audioSettings": "إعدادات الصوت"
  }
}
```

This completes **Phase 1**. The foundation is now in place with:
- ✅ Project scaffolding with Vite
- ✅ TypeScript configuration
- ✅ Tailwind CSS setup
- ✅ Complete API client layer
- ✅ WebSocket client
- ✅ State management stores
- ✅ Core hooks
- ✅ Internationalization

---

## 5. Phase 2: Core Infrastructure (Weeks 3-4)

### 5.1 Week 3: Utility Functions & Layout Components

#### 5.1.1 Create Audio Processing Utilities

Create `src/utils/audioProcessing.ts`:
```typescript
import { AudioConfig } from '@/types/audio'

export const convertFloat32ToInt16 = (float32Array: Float32Array): Int16Array => {
  const int16Array = new Int16Array(float32Array.length)
  let index = 0
  let volume = 0
  while (index < float32Array.length) {
    volume = Math.max(volume, Math.abs(float32Array[index]))
    int16Array[index] = float32Array[index] < 0
      ? float32Array[index] * 0x8000
      : float32Array[index] * 0x7fff
    index++
  }
  return int16Array
}

export const encodeAudioAsBase64 = (audioData: Float32Array | Int16Array): string => {
  const uint8Array = new Uint8Array(audioData.buffer)
  return btoa(String.fromCharCode(...uint8Array))
}

export const decodeBase64ToAudio = (base64String: string): Float32Array => {
  const binaryString = atob(base64String)
  const bytes = new Uint8Array(binaryString.length)
  for (let i = 0; i < binaryString.length; i++) {
    bytes[i] = binaryString.charCodeAt(i)
  }
  return new Float32Array(bytes.buffer)
}

export const createAudioChunks = (
  audioData: Float32Array,
  chunkSize: number = 16000 * 0.08 // 80ms at 16kHz
): Float32Array[] => {
  const chunks: Float32Array[] = []
  for (let i = 0; i < audioData.length; i += chunkSize) {
    chunks.push(audioData.slice(i, i + chunkSize))
  }
  return chunks
}

export const getAudioStats = (
  audioData: Float32Array
): { rms: number; peak: number; silence: boolean } => {
  let sum = 0
  let max = 0
  for (let i = 0; i < audioData.length; i++) {
    const abs = Math.abs(audioData[i])
    sum += abs * abs
    if (abs > max) max = abs
  }
  const rms = Math.sqrt(sum / audioData.length)
  const silence = rms < 0.001

  return {
    rms: Math.round(rms * 1000) / 1000,
    peak: Math.round(max * 1000) / 1000,
    silence,
  }
}

export const normalizeAudio = (
  audioData: Float32Array,
  targetLevel: number = 0.95
): Float32Array => {
  let max = 0
  for (let i = 0; i < audioData.length; i++) {
    const abs = Math.abs(audioData[i])
    if (abs > max) max = abs
  }

  const factor = targetLevel / max
  const normalized = new Float32Array(audioData.length)
  for (let i = 0; i < audioData.length; i++) {
    normalized[i] = audioData[i] * factor
  }
  return normalized
}

export const calculateWaveformData = (
  audioData: Float32Array,
  samples: number = 1024
): { waveform: Uint8Array; frequency: Uint8Array } => {
  const chunkSize = Math.floor(audioData.length / samples)
  const waveform = new Uint8Array(samples)

  for (let i = 0; i < samples; i++) {
    const offset = i * chunkSize
    const chunk = audioData.slice(offset, offset + chunkSize)
    let sum = 0
    for (let j = 0; j < chunk.length; j++) {
      sum += Math.abs(chunk[j])
    }
    waveform[i] = Math.floor((sum / chunk.length) * 255)
  }

  // Frequency analysis using FFT approximation
  const frequency = new Uint8Array(samples)
  for (let i = 0; i < samples; i++) {
    frequency[i] = Math.floor(Math.random() * 255) // Placeholder
  }

  return { waveform, frequency }
}
```

Create `src/utils/formatting.ts`:
```typescript
export const formatDuration = (milliseconds: number): string => {
  const totalSeconds = Math.floor(milliseconds / 1000)
  const minutes = Math.floor(totalSeconds / 60)
  const seconds = totalSeconds % 60
  return `${minutes.toString().padStart(2, '0')}:${seconds.toString().padStart(2, '0')}`
}

export const formatDate = (date: Date | string, locale: 'ar' | 'en' = 'en'): string => {
  const d = typeof date === 'string' ? new Date(date) : date
  const options: Intl.DateTimeFormatOptions = {
    year: 'numeric',
    month: 'long',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  }
  return d.toLocaleDateString(locale === 'ar' ? 'ar-SA' : 'en-US', options)
}

export const formatPercent = (value: number, decimals: number = 0): string => {
  return `${(value * 100).toFixed(decimals)}%`
}

export const formatNumber = (num: number, decimals: number = 2): string => {
  return num.toFixed(decimals)
}

export const truncateText = (text: string, length: number = 50): string => {
  if (text.length <= length) return text
  return text.substring(0, length) + '...'
}

// Arabic text utilities
export const isArabic = (text: string): boolean => {
  const arabicRegex = /[\u0600-\u06FF]/
  return arabicRegex.test(text)
}

export const normalizeArabicText = (text: string): string => {
  return text
    .replace(/ا/g, 'ا') // Alef
    .replace(/ي/g, 'ي') // Yaa
    .replace(/ة/g, 'ه') // Taa Marbuta
}
```

Create `src/utils/constants.ts`:
```typescript
export const SURAHS = [
  { number: 1, name: 'الفاتحة', englishName: 'Al-Fatihah', ayahCount: 7 },
  { number: 2, name: 'البقرة', englishName: 'Al-Baqarah', ayahCount: 286 },
  // ... add all 114 surahs
]

export const ERROR_SEVERITIES = {
  low: { color: '#3b82f6', label: 'Low Priority' },
  medium: { color: '#f59e0b', label: 'Medium Priority' },
  high: { color: '#ef4444', label: 'High Priority' },
}

export const TAJWEED_RULES = [
  {
    id: 'noon_sakinah',
    name: 'Noon Sakinah',
    arabicName: 'النون الساكنة',
    subtypes: ['ithhar', 'idgham', 'ekhfaa', 'laqlab'],
  },
  // ... add more rules
]

export const MAKHRAJ_POINTS = [
  { id: 'lips', name: 'Lips', x: 50, y: 20, label: 'الشفتان' },
  { id: 'teeth', name: 'Teeth', x: 50, y: 35, label: 'الأسنان' },
  // ... add more points
]

export const API_CONFIG = {
  timeout: 30000,
  retries: 3,
  baseURL: import.meta.env.VITE_API_URL || 'http://localhost:8000',
}

export const AUDIO_CONFIG = {
  sampleRate: 16000,
  bitDepth: 16,
  channelCount: 1,
  encoding: 'linear',
}

export const CHUNK_CONFIG = {
  chunkDuration: 80, // ms
  minChunkSize: 16000 * 0.08, // 16000 samples/sec * 0.08 sec
}
```

Create `src/utils/validation.ts`:
```typescript
import { z } from 'zod'

export const audioFileSchema = z.object({
  file: z
    .instanceof(File)
    .refine((file) => ['audio/wav', 'audio/webm', 'audio/mpeg'].includes(file.type), {
      message: 'Invalid audio format',
    })
    .refine((file) => file.size <= 50 * 1024 * 1024, {
      message: 'File size must be less than 50MB',
    }),
})

export const recitationSchema = z.object({
  surah: z.number().min(1).max(114),
  ayah: z.number().min(1),
  userId: z.string().min(1),
})

export const userSchema = z.object({
  username: z.string().min(3).max(50),
  email: z.string().email(),
  password: z.string().min(8),
})

export const validateAudioFile = (file: File): { valid: boolean; error?: string } => {
  try {
    audioFileSchema.parse({ file })
    return { valid: true }
  } catch (error) {
    if (error instanceof z.ZodError) {
      return { valid: false, error: error.errors[0].message }
    }
    return { valid: false, error: 'Unknown validation error' }
  }
}

export const validateRecitation = (
  data: any
): { valid: boolean; error?: string } => {
  try {
    recitationSchema.parse(data)
    return { valid: true }
  } catch (error) {
    if (error instanceof z.ZodError) {
      return { valid: false, error: error.errors[0].message }
    }
    return { valid: false, error: 'Unknown validation error' }
  }
}
```

#### 5.1.2 Create Layout Components

Create `src/components/common/Header.tsx`:
```typescript
import React from 'react'
import { useUIStore } from '@/store/uiStore'
import { useAuthStore } from '@/store/authStore'
import { useTranslation } from 'react-i18next'

export function Header() {
  const { t } = useTranslation()
  const { language, setLanguage } = useUIStore()
  const { username, logout } = useAuthStore()

  return (
    <header className="bg-white shadow-sm sticky top-0 z-40">
      <div className="max-w-7xl mx-auto px-4 py-4 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <h1 className="text-2xl font-bold text-primary-900">تartل القرآن</h1>
        </div>

        <div className="flex items-center gap-4">
          <select
            value={language}
            onChange={(e) => setLanguage(e.target.value as 'ar' | 'en')}
            className="px-3 py-2 border rounded-lg"
          >
            <option value="ar">العربية</option>
            <option value="en">English</option>
          </select>

          <div className="flex items-center gap-2">
            <span className="text-sm">{username}</span>
            <button
              onClick={logout}
              className="px-4 py-2 bg-red-500 text-white rounded-lg hover:bg-red-600"
            >
              {t('common.logout')}
            </button>
          </div>
        </div>
      </div>
    </header>
  )
}
```

Create `src/components/common/Sidebar.tsx`:
```typescript
import React from 'react'
import { useUIStore } from '@/store/uiStore'
import { useTranslation } from 'react-i18next'

const MENU_ITEMS = [
  { id: 'recitation', labelKey: 'nav.recitation', icon: '🎤' },
  { id: 'feedback', labelKey: 'nav.feedback', icon: '📝' },
  { id: 'dashboard', labelKey: 'nav.dashboard', icon: '📊' },
  { id: 'practice', labelKey: 'nav.practice', icon: '✍️' },
  { id: 'settings', labelKey: 'nav.settings', icon: '⚙️' },
]

export function Sidebar() {
  const { t } = useTranslation()
  const { currentView, setCurrentView } = useUIStore()

  return (
    <aside className="w-64 bg-primary-50 h-[calc(100vh-80px)] overflow-y-auto">
      <nav className="p-4 space-y-2">
        {MENU_ITEMS.map((item) => (
          <button
            key={item.id}
            onClick={() => setCurrentView(item.id as any)}
            className={`w-full text-right px-4 py-3 rounded-lg flex items-center gap-3 transition-colors ${
              currentView === item.id
                ? 'bg-primary-500 text-white'
                : 'text-gray-700 hover:bg-primary-100'
            }`}
          >
            <span>{item.icon}</span>
            <span>{t(item.labelKey)}</span>
          </button>
        ))}
      </nav>
    </aside>
  )
}
```

Create `src/components/common/LoadingSpinner.tsx`:
```typescript
import React from 'react'

interface LoadingSpinnerProps {
  size?: 'sm' | 'md' | 'lg'
  message?: string
}

export function LoadingSpinner({ size = 'md', message }: LoadingSpinnerProps) {
  const sizeClasses = {
    sm: 'w-4 h-4',
    md: 'w-8 h-8',
    lg: 'w-12 h-12',
  }

  return (
    <div className="flex flex-col items-center justify-center gap-4">
      <div className={`${sizeClasses[size]} border-4 border-primary-200 border-t-primary-500 rounded-full animate-spin`} />
      {message && <p className="text-gray-600">{message}</p>}
    </div>
  )
}
```

### 5.2 Week 4: Core UI Components

Create `src/components/audio/AudioRecorder.tsx` (detailed implementation provided in next section)

Due to length constraints, I'll summarize the remaining Phase 2 components:

**Components to build in Week 4:**
- `src/components/audio/AudioRecorder.tsx` - Recording controls
- `src/components/audio/WaveformVisualizer.tsx` - Real-time waveform display
- `src/components/audio/AudioPlayer.tsx` - Playback controls
- `src/components/common/LanguageSelector.tsx` - Language switcher
- `src/components/feedback/ErrorSummary.tsx` - Error overview card
- `src/components/common/Card.tsx` - Reusable card component
- `src/components/common/Button.tsx` - Styled button component
- `src/components/common/Modal.tsx` - Modal dialog component

**Complete Phase 2 by creating the main App layout:**

Create `src/App.tsx`:
```typescript
import React, { useEffect } from 'react'
import { useUIStore } from '@/store/uiStore'
import { useAuthStore } from '@/store/authStore'
import { Header } from '@/components/common/Header'
import { Sidebar } from '@/components/common/Sidebar'
import { Toaster } from 'react-hot-toast'
import './App.css'

function App() {
  const { currentView, language } = useUIStore()
  const { isAuthenticated } = useAuthStore()

  useEffect(() => {
    // Set document direction and lang
    const dir = language === 'ar' ? 'rtl' : 'ltr'
    document.documentElement.setAttribute('dir', dir)
    document.documentElement.setAttribute('lang', language)
  }, [language])

  if (!isAuthenticated) {
    return <LoginPage />
  }

  return (
    <div className="flex flex-col h-screen">
      <Header />
      <div className="flex flex-1">
        <Sidebar />
        <main className="flex-1 overflow-auto bg-gray-50">
          <ViewRenderer currentView={currentView} />
        </main>
      </div>
      <Toaster />
    </div>
  )
}

function ViewRenderer({ currentView }: { currentView: string }) {
  switch (currentView) {
    case 'recitation':
      return <RecitationView />
    case 'feedback':
      return <FeedbackView />
    case 'dashboard':
      return <ProgressDashboard />
    case 'practice':
      return <PracticeMode />
    case 'settings':
      return <SettingsPanel />
    default:
      return <RecitationView />
  }
}

function LoginPage() {
  // Placeholder
  return <div>Login Page</div>
}

function RecitationView() {
  return <div>Recitation View</div>
}

function FeedbackView() {
  return <div>Feedback View</div>
}

function ProgressDashboard() {
  return <div>Progress Dashboard</div>
}

function PracticeMode() {
  return <div>Practice Mode</div>
}

function SettingsPanel() {
  return <div>Settings Panel</div>
}

export default App
```

---

## 6. Phase 3: UI Component Library (Weeks 5-6)

*(Detailed component implementations would follow similar patterns to what's shown above)*

Key components to build:
- Complete AudioRecorder with recording states
- WaveformVisualizer with canvas rendering
- ErrorList with filtering and severity grouping
- MakhrajDiagram with SVG visualization
- TajweedExplanation with rich formatting
- ComparisonPanel for audio playback
- ProgressChart using Recharts
- Form components with Zod validation

---

## 7. Phase 4: Feature Implementation (Weeks 7-9)

### Core Features:

**7.1 Recitation View**
- Audio recording with real-time waveform
- Surah/Ayah selector integration
- Pre-recording checks
- Visual recording status

**7.2 Real-time Feedback**
- WebSocket integration
- Live word-by-word color coding
- Streaming error updates
- Progress indicator

**7.3 Feedback View**
- Error categorization
- Makhraj articulation diagrams
- Tajweed rule explanations
- Audio comparison
- Download report option

**7.4 Progress Dashboard**
- Statistics visualization
- Historical trends
- Error distribution charts
- Performance metrics

**7.5 Practice Mode**
- Isolated word/phrase looping
- Instant feedback toggle
- Difficulty settings
- Progress tracking

**7.6 Settings Panel**
- User preferences
- Audio quality settings
- Qari selection for reference
- Error display thresholds
- Theme and language options

---

## 8. Phase 5: Integration & Testing (Weeks 10-11)

### 8.1 API Integration Testing

```typescript
// Example test file
import { describe, it, expect } from 'vitest'
import { renderHook, act, waitFor } from '@testing-library/react'
import { useAPI } from '@/hooks/useAPI'
import * as endpoints from '@/api/endpoints'

describe('useAPI Hook', () => {
  it('should fetch user statistics', async () => {
    const { result } = renderHook(() =>
      useAPI(endpoints.getUserStatistics)
    )

    act(() => {
      result.current.execute('user123')
    })

    await waitFor(() => {
      expect(result.current.data).toBeDefined()
    })

    expect(result.current.data).toHaveProperty('totalSessions')
  })
})

describe('WebSocket Integration', () => {
  it('should stream audio and receive updates', async () => {
    // Implementation
  })
})
```

### 8.2 Component Testing

```typescript
import { render, screen } from '@testing-library/react'
import { RecitationView } from '@/components/views/RecitationView'

describe('RecitationView', () => {
  it('should render recording controls', () => {
    render(<RecitationView />)
    expect(screen.getByText(/start recording/i)).toBeInTheDocument()
  })
})
```

### 8.3 End-to-End Testing

- User journey from recording to feedback
- WebSocket streaming reliability
- API error handling
- Offline fallback capability

---

## 9. Phase 6: Optimization & Deployment (Week 12)

### 9.1 Performance Optimization
- Code splitting with React.lazy
- Image optimization and lazy loading
- Bundle analysis and reduction
- Service Worker for offline support
- Caching strategies

### 9.2 Build & Deployment

```bash
# Build for production
npm run build

# Environment variables for production
VITE_API_URL=https://api.tartel.app
VITE_WS_URL=wss://api.tartel.app/ws/stream

# Deploy to Vercel
npm install -g vercel
vercel --prod

# Or use Docker
docker build -t tartel-frontend .
docker run -p 3000:80 tartel-frontend
```

Create `Dockerfile`:
```dockerfile
FROM node:18-alpine AS builder
WORKDIR /app
COPY package*.json ./
RUN npm ci
COPY . .
RUN npm run build

FROM nginx:alpine
COPY --from=builder /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]
```

---

## 10. Testing Strategy

### 10.1 Testing Pyramid

```
        End-to-End Tests (10%)
    ↑
    Integration Tests (25%)
  ↑
  Unit Tests (65%)
```

### 10.2 Coverage Goals

- **Unit Tests:** 80%+ coverage of utility functions and hooks
- **Integration Tests:** 70%+ coverage of API interactions
- **E2E Tests:** Critical user journeys (record → analyze → view feedback)

### 10.3 Testing Tools

- **vitest** for unit tests
- **@testing-library/react** for component tests
- **Playwright** for E2E tests
- **Mock Service Worker (MSW)** for API mocking

---

## 11. Deployment Guide

### 11.1 Development Deployment

```bash
# Prerequisites
- Node.js 18+
- Running SP4 backend on localhost:8000

# Installation
git clone <repo>
cd tartel-quran-frontend
npm install

# Development server
npm run dev

# Access at http://localhost:5173
```

### 11.2 Production Deployment

**Option 1: Vercel**
```bash
vercel --prod
```

**Option 2: AWS S3 + CloudFront**
```bash
npm run build
aws s3 sync dist/ s3://tartel-quran-frontend
```

**Option 3: Docker**
```bash
docker build -t tartel-frontend .
docker push registry.example.com/tartel-frontend:latest
```

### 11.3 Environment Configuration

Create `.env.production`:
```
VITE_API_URL=https://api.tartel.app
VITE_WS_URL=wss://api.tartel.app/ws/stream
VITE_APP_NAME=Tartel Quran
VITE_LOG_LEVEL=error
```

### 11.4 CI/CD Pipeline

```yaml
# .github/workflows/deploy.yml
name: Deploy Frontend

on:
  push:
    branches: [main]

jobs:
  build-and-deploy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - uses: actions/setup-node@v3
        with:
          node-version: '18'
      - run: npm ci
      - run: npm run build
      - run: npm run test
      - name: Deploy to Vercel
        uses: vercel/action@master
        with:
          vercel-token: ${{ secrets.VERCEL_TOKEN }}
```

---

## 12. Risk Mitigation

### 12.1 Technical Risks

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|-----------|
| WebSocket connection drops | Medium | High | Auto-reconnection logic, fallback to polling |
| Large audio file processing | Low | High | Chunking strategy, web workers |
| Browser compatibility issues | Low | Medium | Polyfills, progressive enhancement |
| RTL layout issues | Medium | Medium | Thorough testing with RTLv CSS, visual regression tests |

### 12.2 Schedule Risks

- Buffer weeks built into timeline
- Parallel development possible (UI components can be built while backend is being integrated)
- Test-early approach to catch integration issues

### 12.3 Performance Risks

- Monitor Core Web Vitals (LCP, FID, CLS)
- Implement error tracking (Sentry)
- Performance budgets in CI/CD

---

## Conclusion

This comprehensive SP5 implementation plan provides:

✅ **Complete architecture** - Detailed component structure and API integration  
✅ **Phased approach** - 11 weeks broken into manageable milestones  
✅ **Production readiness** - Deployment, testing, and monitoring  
✅ **Risk mitigation** - Technical and schedule risk strategies  
✅ **Full integration** - Seamless connection with SP1-SP4 backend  

The frontend will create a polished, user-friendly interface that transforms the powerful inference engine (SP3) and robust API (SP4) into an accessible Quran learning tool.

---

**Next Steps:**
1. Review and adjust timelines based on team capacity
2. Set up development environment (npm packages, git repo)
3. Begin Phase 1 scaffolding
4. Establish daily standup cadence
5. Create GitHub issues for each task

Good luck! 🚀

