# SignSpeak AI

Real-time **250-class American Sign Language** recognition with a pretrained
Transformer, multilingual translation (English → Hindi / Kannada / Malayalam),
text-to-speech and a feedback form. React + Vite frontend, FastAPI backend, deployable
on Vercel (frontend) and Render (backend).

There is **no authentication** — the app is fully public.

---

## Architecture

```
Browser (React + Vite, Vercel)
  ├── getUserMedia()  → <video> preview (local)
  ├── <canvas>        → JPEG frames (~14 FPS, 640×480)
  │
  ├── POST /detection/session ─────────────► short-lived single-use ticket
  ├── WS   /ws/detection?ticket=… ────────► frames in, prediction events out
  ├── POST /translate ────────────────────► English → hi / kn / ml
  └── POST /feedback ─────────────────────► public JSON storage

FastAPI backend (Render, CPU)
  ├── OpenCV decode + horizontal mirror (matches the original demo)
  ├── MediaPipe Tasks: hands (2) + face (76 landmarks) + pose (12 landmarks)
  ├── 390 features per frame → 64-frame sliding window
  ├── Pretrained SignTransformer (torch, eval + inference_mode, loaded once)
  └── Per-session stability filter → accepted words → sentence
```

The webcam is **only** accessed by the browser. The backend never opens a camera
device, so it runs unchanged on Render.

---

## Model

| Item | Value |
|------|-------|
| Checkpoint | `backend/app/ml/asl_transformer/sign_transformer_best.pth` |
| Class map | `backend/app/ml/asl_transformer/label_map_transformer.json` |
| Classes | 250 (order preserved exactly, never re-sorted) |
| Features / frame | 390 = hands 126 + face 228 + pose 36 |
| Sequence length | 64 frames |
| Architecture | Transformer encoder, mean+max pooling |
| `d_model` / heads / layers / FF | 256 / 8 / 4 / 512 |
| Dropout | 0.3 |

Feature extraction is a direct port of the upstream
`ASL-translator-main/.../src/live_demo_transformer.py`:

1. Frame is mirrored (`cv2.flip(frame, 1)`) — same as the original demo.
2. Hands are written as `[left 21×3][right 21×3]` using MediaPipe handedness labels;
   a missing hand leaves 63 zeros.
3. 76 fixed face indices × 3 → 228 values.
4. 12 fixed pose indices × 3 → 36 values.
5. Missing detections are zero-filled *in place* (never re-ordered).
6. Predictions start at 10 buffered frames, zero-padded to 64; longer buffers are
   centre-cropped.
7. A label is accepted only when it is top-1, above 0.3 confidence, and stable for
   25 consecutive frames — identical to the original demo.

The upstream project (`ASL-translator-main/`) is left untouched and its licence is
preserved in `backend/app/ml/asl_transformer/LICENSE.ASL-translator`.

---

## Project layout

```
backend/
  app/
    ml/asl_transformer/       model.py, feature_extraction.py, inference.py,
                              prediction_manager.py, checkpoint + label map
    routes/                   detection.py (HTTP + WebSocket), translation.py, feedback.py
    services/                 detection_service.py, session_service.py,
                              translation_service.py, feedback_service.py
    config.py  schemas.py  main.py
  mediapipe/                  hand / face / pose .task models
  tests/                      pytest suite (47 tests)
  legacy/                     archived pickle/JWT-era code (not imported)
frontend/
  src/
    components/  hooks/useDetectionSocket.js  pages/  services/  utils/
  vercel.json                 SPA rewrites
render.yaml                   Render blueprint for the backend
ASL-translator-main/          original upstream project (reference only)
legacy_flask/                 archived Flask-era files (not used)
```

---

## Local development

### Backend

```bash
cd backend
python -m venv venv
# Windows: venv\Scripts\activate    macOS/Linux: source venv/bin/activate
pip install -r requirements.txt

# CPU-only PyTorch (if the "+cpu" pin is not resolved by your platform):
# pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu

uvicorn app.main:app --reload --port 8000
```

Health check: <http://localhost:8000/health> · Docs: <http://localhost:8000/docs>

### Frontend

```bash
cd frontend
npm install
npm run dev          # http://localhost:3000
```

`frontend/.env` (see `.env.example`):

```env
VITE_API_BASE_URL=http://localhost:8000
VITE_APP_NAME=SignSpeak AI
```

Open <http://localhost:3000/detection>, click **Start Detection**, allow the camera,
hold a sign until the buffer bar fills and the word is accepted.

---

## API

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/` | Service info |
| GET | `/health` | Status, model loaded, class count, active sessions |
| POST | `/detection/session` | Issue a single-use WebSocket ticket (`expires_in`, `ws_url`) |
| GET | `/detection/status` | Active / max sessions |
| WS | `/ws/detection?ticket=…` | Binary JPEG frames up, JSON prediction events down |
| POST | `/translate` | `{text, language}` → `{success, translated_text}` |
| POST | `/feedback` | `{feedback}` → `{success, message}` |

### WebSocket protocol

Client → server:

* **binary**: a JPEG/PNG frame (max 400 KB, max 640 px wide).
* **text JSON** control messages: `{"action":"clear"}`, `{"action":"clear_sentence"}`,
  `{"action":"set_sentence","text":"…"}`, `{"action":"add_space"}`,
  `{"action":"remove_last_word"}`.

Server → client:

```jsonc
{"type":"ready","classes":250,"seq_len":64,"buffer_size":64}
{"type":"prediction","sign":"hello","confidence":0.87,
 "top":[{"sign":"hello","confidence":0.87}, …],
 "status":"predicting","buffer_fill":1.0,"sentence":"hello mom","accepted":"mom"}
{"type":"sentence","sentence":"…"}          // answer to a control message
{"type":"error","message":"…"}
```

Close codes: `4401` invalid/expired ticket, `4429` capacity reached, `4408` session
timeout, `1011` engine unavailable.

---

## Deployment

### Backend → Render

1. New **Web Service** → this repository.
2. **Root Directory**: `backend`
3. **Build Command**: `pip install -r requirements.txt`
4. **Start Command**: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
5. **Health Check Path**: `/health`
6. Instance type: **Starter or larger** — MediaPipe + PyTorch exceed the 512 MB free
   instance and the free tier sleeps, which drops WebSockets.
7. Environment variables:
   * `PYTHON_VERSION=3.12.10`
   * `CORS_ORIGINS=https://your-frontend.vercel.app`
   * optional: `MAX_CONCURRENT_SESSIONS`, `FEEDBACK_FILE`, `ENVIRONMENT`

WebSockets are supported natively on Render; no extra configuration is required.
The `sign_transformer_best.pth` checkpoint (9.4 MB) and the three `.task` models
(17 MB) are committed, so the build does not download them.

`render.yaml` at the repository root can also be used as a Blueprint.

### Frontend → Vercel

1. Import the repository, **Root Directory**: `frontend`.
2. Framework preset: Vite. Build: `npm run build`. Output: `dist`.
3. Environment variables:
   * `VITE_API_BASE_URL=https://your-backend.onrender.com`
   * `VITE_APP_NAME=SignSpeak AI`
   * optional `VITE_WS_BASE_URL` (defaults to `VITE_API_BASE_URL` with ws/wss)
4. `frontend/vercel.json` rewrites all routes to `index.html` for SPA routing.

Set the backend `CORS_ORIGINS` to the exact Vercel production URL (and any preview
domains you use).

---

## Tests

```bash
cd backend
python -m pytest -q
```

Last run in this repository: **47 passed**.

Coverage includes checkpoint/architecture/label-map verification, MediaPipe asset
presence, 390-feature extraction (including blank frames = all zeros, no hand),
sequence padding/cropping, determinism, top-5 ordering, index→label mapping,
stability/sentence rules, ticket lifecycle, WebSocket ticket rejection, frame
decoding, invalid and oversized frames, control messages, session-slot release,
translation (mocked upstream), feedback validation and CORS.

```bash
cd frontend
npm run build     # production build
```

---

## Security / limits

* CORS restricted to configured origins; credentials disabled.
* Frame size (400 KB), frame dimensions, and processing rate are bounded; only the
  newest frame per session is kept, so load cannot queue up.
* At most `MAX_CONCURRENT_SESSIONS` (default 4) detection sessions.
* WebSocket access requires a single-use, 60-second ticket; sessions expire after
  15 minutes. No long-lived credentials appear in URLs.
* Translation and feedback inputs are length-limited; feedback writes are atomic and
  concurrency-safe.
* No webcam frames are stored; model assets are not exposed as static files.
* The keyless Google translation endpoint is used — no API keys or paid services.

---

## Known limitations

* Recognized words are **isolated ASL signs**, not a grammatical ASL→English
  translation. The sentence builder is a practical word accumulator.
* The 64-frame buffer fills at the rate the backend can process frames (~5–10 fps on
  CPU), so a word takes a few seconds to be accepted.
* Feedback is stored in a JSON file. On Render's ephemeral filesystem it resets on
  deploy/restart; attach a persistent disk (and set `FEEDBACK_FILE`) for durability.
* Translation relies on Google's public endpoint; it can be rate-limited and returns a
  clear error message if unavailable.
* Recognition quality depends on lighting, camera quality and staying inside the
  gestures the model was trained on (Kaggle "Google ASL Signs", 250 signs).
