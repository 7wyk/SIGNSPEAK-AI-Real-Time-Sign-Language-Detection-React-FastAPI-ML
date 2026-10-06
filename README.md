# SignSpeak AI - Real-Time Sign Language Translation System

![SignSpeak AI](https://img.shields.io/badge/AI-Powered-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green) ![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10+-orange) ![Python](https://img.shields.io/badge/Python-3.12-yellow) ![React](https://img.shields.io/badge/React-18-61dafb)

## 📋 Table of Contents
- [Overview](#overview)
- [Key Features](#key-features)
- [Technical Architecture](#technical-architecture)
- [Technology Stack](#technology-stack)
- [System Requirements](#system-requirements)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [API Endpoints](#api-endpoints)
- [API Documentation](#api-documentation)
- [Machine Learning Model](#machine-learning-model)
- [Frontend Features](#frontend-features)
- [Security Features](#security-features)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)

---

## 🎯 Overview

**SignSpeak AI** is a real-time sign language translation system powered by artificial intelligence. The application uses computer vision and machine learning to detect hand gestures through a webcam, recognize sign language patterns, and translate them into text with multilingual support. This accessibility-first solution aims to break communication barriers for the deaf and hard-of-hearing community.

### Mission
To make technology accessible for everyone by providing seamless, real-time sign language translation that enables effective communication between sign language users and non-signers.

---

## ✨ Key Features

### 🎥 Real-Time Sign Language Detection
- **Live Video Processing**: Captures webcam feed at ~30 FPS via producer/consumer threading architecture
- **Hand Landmark Tracking**: Uses MediaPipe HandLandmarker (Tasks API) to track 21 landmarks on each hand (42 total)
- **Bilateral Detection**: Supports both left and right hand gesture recognition (one-handed signs also supported)
- **Stability Algorithm**: Implements a stability threshold (5 consecutive frames) to prevent false positives
- **Visual Feedback**: Draws hand landmarks and connections on video feed in real-time
- **Non-blocking Pipeline**: Camera capture, ML inference, and video streaming run on separate threads

### 🌐 Multilingual Translation
- **Supported Languages**: Hindi (हिंदी), Kannada (ಕನ್ನಡ), Malayalam (മലയാളം)
- **Google Translate Integration**: Real-time text translation via googletrans
- **Text-to-Speech**: Browser-based speech synthesis for translated text

### 🔐 User Authentication
- **JWT-based Authentication**: Secure token-based auth with 24-hour expiration
- **Password Security**: bcrypt hashing with transparent migration from legacy passwords
- **Protected Routes**: Detection features require authentication

### 🎨 Modern Frontend
- **React 18** with Vite for fast development
- **Framer Motion** animations
- **Tailwind CSS** styling
- **Responsive Design** for all screen sizes

---

## 🏗️ Technical Architecture

```
React/Vite Frontend (port 3000)
        ↓ Axios REST API (polling /get_prediction every 100ms)
        ↓ MJPEG stream via <img src="/video_feed">
FastAPI Backend (port 8000)
        ↓
┌─────────────────────────────────────────────┐
│  Camera Thread (continuous capture at HW FPS)│
│        ↓ latest frame                        │
│  Inference Worker Thread                     │
│        ↓ MediaPipe HandLandmarker            │
│        ↓ 168-feature extraction              │
│        ↓ StandardScaler + RandomForest       │
│        ↓ stability filtering                 │
│  MJPEG Generator (~30 FPS)                   │
└─────────────────────────────────────────────┘
        ↓
Prediction → React UI → Web Speech API
        ↓
Translation (googletrans) → Translated Speech
```

### High-Level Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                     REACT FRONTEND                           │
│  (Vite + React 18 + Tailwind CSS + Framer Motion)           │
│                                                              │
│  ┌─────────┐  ┌──────────┐  ┌───────────┐  ┌────────────┐  │
│  │ Landing │  │  Login /  │  │ Detection │  │  Feedback   │  │
│  │  Page   │  │ Register │  │   Page    │  │    Page     │  │
│  └─────────┘  └──────────┘  └───────────┘  └────────────┘  │
│       │             │             │               │          │
│       └─────────────┴──────┬──────┴───────────────┘          │
│                            │                                 │
│                    Axios HTTP Client                         │
│                   (Bearer JWT Auth)                          │
└────────────────────────────┬─────────────────────────────────┘
                             │ REST API (JSON + MJPEG)
                             ▼
┌──────────────────────────────────────────────────────────────┐
│                    FASTAPI BACKEND                            │
│              (Uvicorn ASGI Server, Port 8000)                │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐   │
│  │                    ROUTES LAYER                       │   │
│  │  /register  /login  /start_detection  /stop_detection│   │
│  │  /video_feed  /get_prediction  /translate  /feedback  │   │
│  └──────────────────────┬───────────────────────────────┘   │
│                         │                                    │
│  ┌──────────────────────▼───────────────────────────────┐   │
│  │                  SERVICES LAYER                       │   │
│  │  UserService  DetectionService  TranslationService    │   │
│  │                FeedbackService                        │   │
│  └──────────────────────┬───────────────────────────────┘   │
│                         │                                    │
│  ┌──────────────────────▼───────────────────────────────┐   │
│  │                   ML PIPELINE                         │   │
│  │  OpenCV → MediaPipe HandLandmarker → Feature Vector  │   │
│  │  → scikit-learn RandomForest → Stable Prediction      │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                              │
│  ┌─────────────┐  ┌──────────────┐  ┌────────────────────┐  │
│  │ JWT Auth    │  │ CORS Middle- │  │ Pydantic Schemas   │  │
│  │ (PyJWT+     │  │ ware         │  │ (Request/Response   │  │
│  │  bcrypt)    │  │              │  │  Validation)        │  │
│  └─────────────┘  └──────────────┘  └────────────────────┘  │
└──────────────────────────────────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────┐
│                      DATA LAYER                              │
│   users.json    feedback.json    body_language.pkl            │
│   (User DB)     (Feedback DB)   (Trained ML Model)           │
└──────────────────────────────────────────────────────────────┘
```

### Data Flow — Detection Pipeline

```
1. User clicks "Start Detection"
       │
2. POST /start_detection (JWT required)
       │
3. Backend opens webcam via OpenCV (640×480, ~30 FPS)
       │
4. Frontend <img src="/video_feed"> starts MJPEG stream
       │
5. For each frame:
   ┌──────────────────────────────────────────────────┐
   │  OpenCV captures BGR frame                        │
   │       ↓                                           │
   │  Convert BGR → RGB                                │
   │       ↓                                           │
   │  MediaPipe HandLandmarker detects hands           │
   │       ↓                                           │
   │  Extract 21 landmarks × 4 values × 2 hands       │
   │  = 168-dimensional feature vector                 │
   │       ↓                                           │
   │  scikit-learn RandomForest predicts sign label    │
   │       ↓                                           │
   │  Stability check: 5 consecutive same predictions  │
   │       ↓                                           │
   │  If stable → update current_prediction            │
   │       ↓                                           │
   │  Draw landmarks + label on frame                  │
   │       ↓                                           │
   │  Encode as JPEG → yield as MJPEG frame            │
   └──────────────────────────────────────────────────┘
       │
6. Frontend polls GET /get_prediction every 100ms
       │
7. Prediction displayed in React UI
       │
8. Web Speech API speaks the prediction aloud
       │
9. User can translate via POST /translate (googletrans)
---

## 🛠️ Technology Stack

### Backend
| Technology | Purpose |
|---|---|
| **FastAPI** | Web framework (async, auto-docs) |
| **Uvicorn** | ASGI server |
| **Pydantic** | Request/response validation |
| **PyJWT** | JWT token handling |
| **passlib + bcrypt** | Password hashing |
| **OpenCV** | Video capture and processing |
| **MediaPipe** (Tasks API) | Hand landmark detection (HandLandmarker) |
| **Scikit-learn 1.6.1** | ML classification (Pipeline: StandardScaler + RandomForest) |
| **googletrans** | Text translation |

### Frontend
| Technology | Purpose |
|---|---|
| **React 18** | UI framework |
| **Vite** | Build tool |
| **Tailwind CSS** | Styling |
| **Axios** | HTTP client |
| **Framer Motion** | Animations |
| **React Router** | Client-side routing |

---

## 💻 System Requirements

- Python 3.12+ (MediaPipe Tasks API requires 3.12+)
- Node.js 18+
- Webcam (for detection features)
- pip (Python package manager)

---

## 🚀 Installation

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/Signspeak-AI.git
cd Signspeak-AI
```

### 2. Backend Setup
```bash
cd backend

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Configure environment variables
cp .env.example .env
# Edit .env with your settings (especially JWT_SECRET_KEY)
```

### 3. Frontend Setup
```bash
cd frontend
npm install
```

### 4. Run the Application

**Start Backend** (from project root):
```bash
cd backend
venv\Scripts\activate
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

**Start Frontend** (in a separate terminal):
```bash
cd frontend
npm run dev
```

### 5. Access the Application
| Service | URL |
|---|---|
| **Frontend** | http://localhost:3000 |
| **Backend API** | http://localhost:8000 |
| **Swagger UI (API Docs)** | http://localhost:8000/docs |
| **ReDoc (API Docs)** | http://localhost:8000/redoc |

---

## 📁 Project Structure

```
Signspeak-AI/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py              # FastAPI application entry point
│   │   ├── config.py            # Pydantic Settings configuration
│   │   ├── security.py          # JWT & password hashing
│   │   ├── dependencies.py      # Auth dependency injection
│   │   ├── schemas.py           # Pydantic request/response models
│   │   ├── routes/
│   │   │   ├── auth.py          # /register, /login
│   │   │   ├── detection.py     # /start_detection, /stop_detection, /video_feed, /get_prediction
│   │   │   ├── translation.py   # /translate
│   │   │   └── feedback.py      # /feedback
│   │   └── services/
│   │       ├── user_service.py       # User CRUD operations
│   │       ├── feedback_service.py   # Feedback storage
│   │       ├── detection_service.py  # ML pipeline & camera management
│   │       └── translation_service.py
│   ├── tests/
│   │   └── test_api.py
│   ├── requirements.txt
│   ├── .env
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── context/AuthContext.jsx
│   │   ├── services/api.js
│   │   ├── hooks/usePrediction.js
│   │   ├── pages/
│   │   │   ├── Landing.jsx
│   │   │   ├── Login.jsx
│   │   │   ├── Register.jsx
│   │   │   ├── Detection.jsx
│   │   │   └── Feedback.jsx
│   │   └── components/
│   │       └── ProtectedRoute.jsx
│   ├── .env
│   └── package.json
├── body_language.pkl            # Trained ML model
├── users.json                   # User storage
├── feedback.json                # Feedback storage
└── README.md
```

---

## 🔌 API Endpoints

### Public Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | API info and status |
| `POST` | `/register` | Register new user |
| `POST` | `/login` | Login and get JWT token |
| `POST` | `/feedback` | Submit feedback |

### Protected Endpoints (require JWT)

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/start_detection` | Start webcam and detection |

### Detection Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/stop_detection` | Stop detection |
| `GET` | `/video_feed` | MJPEG video stream |
| `GET` | `/get_prediction` | Current sign prediction |
| `POST` | `/translate` | Translate text |

---

## 📖 API Documentation

FastAPI provides automatic interactive API documentation:

- **Swagger UI**: http://localhost:8000/docs — Interactive API explorer
- **ReDoc**: http://localhost:8000/redoc — Clean API reference

---

## 🧠 Machine Learning Model

- **Model File**: `body_language.pkl`
- **Pipeline**: `StandardScaler → RandomForestClassifier(max_depth=10, n_jobs=-1)`
- **Framework**: Scikit-learn 1.6.1
- **Recognized Signs**: `bye`, `deaf`, `hello`, `i love you`, `me`, `no`, `sorry`, `thank you`, `what`, `where`, `why`, `yes`
- **Features**: 168 total (84 per hand × 2 hands)
  - 21 landmarks per hand
  - 4 values per landmark (x, y, z, visibility)
  - Feature columns: `right_hand_0_x`, `right_hand_0_y`, ..., `left_hand_20_v`
  - Order: right hand (84) + left hand (84)
- **One-handed support**: Missing hand is zero-filled (84 zeros)
- **Stability**: 5 consecutive identical predictions required before acceptance
- **Input**: MediaPipe HandLandmarker (Tasks API) landmarks
- **Camera**: 640×480 via DirectShow (`CAP_DSHOW`)
- **Video stream**: ~30 FPS MJPEG

---

## 🔐 Security Features

- **JWT Authentication**: HS256 tokens with 24-hour expiration
- **Password Hashing**: bcrypt via passlib (with transparent upgrade from legacy plaintext)
- **CORS**: Restricted to configured frontend origins
- **Environment Variables**: Secrets stored in `.env` (not committed to git)

---

## ⚙️ Configuration

All configuration is via environment variables in `backend/.env`:

| Variable | Default | Description |
|---|---|---|
| `JWT_SECRET_KEY` | `your-secret-key-here` | Secret for JWT signing |
| `JWT_EXPIRATION_HOURS` | `24` | JWT token lifetime |
| `CORS_ORIGINS` | `http://localhost:5173,http://localhost:3000` | Allowed CORS origins |

---

## 🔧 Troubleshooting

### Camera not working
- Ensure no other application is using the webcam
- Check camera permissions in your OS settings
- On Windows, the app uses `CAP_DSHOW` backend

### mediapipe installation issues
- Requires Python 3.12+ (mediapipe 0.10.35 uses the Tasks API; `mp.solutions.holistic` is removed)
- The backend uses `hand_landmarker.task` model file in the `backend/` directory
- On some systems: `pip install mediapipe --no-cache-dir`

### googletrans errors
- The `googletrans==4.0.0rc1` package requires specific pinned dependencies
- If translation fails, check your internet connection

### CORS errors
- Verify `CORS_ORIGINS` in `backend/.env` matches your frontend URL
- Default allows `http://localhost:5173` and `http://localhost:3000`

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is for educational purposes.
