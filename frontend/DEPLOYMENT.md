# SignSpeak AI — Deployment Guide

The application is two services:

* **Backend** — FastAPI + PyTorch + MediaPipe on **Render** (WebSocket detection).
* **Frontend** — React + Vite static build on **Vercel**.

The browser captures webcam frames; the backend never needs a camera device.

---

## 1. Deploy the backend (Render)

1. Push this repository to GitHub.
2. Render Dashboard → **New → Web Service** → connect the repository.
3. Settings:
   * **Root Directory**: `backend`
   * **Build Command**: `pip install -r requirements.txt`
   * **Start Command**: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   * **Health Check Path**: `/health`
   * **Instance Type**: Starter or larger (free tier sleeps and has too little RAM for
     PyTorch + MediaPipe).
4. Environment variables:

   | Key | Value |
   |-----|-------|
   | `PYTHON_VERSION` | `3.12.10` |
   | `ENVIRONMENT` | `production` |
   | `CORS_ORIGINS` | `https://your-frontend.vercel.app` |
   | `MAX_CONCURRENT_SESSIONS` | `4` (optional) |
   | `FEEDBACK_FILE` | `/var/data/feedback.json` (optional, needs a disk) |

5. Deploy and confirm `https://<service>.onrender.com/health` returns
   `{"status":"ok","model_loaded":true,"classes":250,...}`.
6. WebSockets work out of the box on Render — no extra setting.

Alternatively apply `render.yaml` from the repository root as a Blueprint.

---

## 2. Deploy the frontend (Vercel)

1. Vercel → **Add New → Project** → import the repository.
2. **Root Directory**: `frontend`
3. Framework preset **Vite**; Build Command `npm run build`; Output `dist`.
4. Environment variables:

   | Key | Value |
   |-----|-------|
   | `VITE_API_BASE_URL` | `https://<your-service>.onrender.com` |
   | `VITE_APP_NAME` | `SignSpeak AI` |
   | `VITE_WS_BASE_URL` | optional, defaults to `VITE_API_BASE_URL` with `wss://` |

5. Deploy. `vercel.json` rewrites every path to `index.html` so `/detection` and
   `/feedback` work on refresh.
6. Return to Render and set `CORS_ORIGINS` to the final Vercel URL, then redeploy the
   backend.

---

## 3. Verify the deployment

* `GET /health` → `model_loaded: true`, `classes: 250`.
* Open the Vercel site → **Detection** → **Start Detection**; the browser asks for
  camera permission.
* Hold a sign until the buffer bar fills; the word appears in *Recognized Text*.
* Choose Hindi/Kannada/Malayalam → **Translate** → translated text + speech.
* Submit the feedback form (public, no account).

If the WebSocket fails in the browser console, check that `VITE_API_BASE_URL` uses
`https://` (so the socket uses `wss://`) and that the backend `CORS_ORIGINS` exactly
matches the frontend origin (scheme + host, no trailing slash).

---

## 4. Local production check

```bash
# backend
cd backend && uvicorn app.main:app --port 8000

# frontend
cd frontend && npm run build && npm run preview
```

Visit `http://localhost:4173` and point `VITE_API_BASE_URL` at
`http://localhost:8000` for local testing.
