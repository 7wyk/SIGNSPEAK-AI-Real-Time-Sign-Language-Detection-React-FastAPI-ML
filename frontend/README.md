# SignSpeak AI — Frontend

React 18 + Vite frontend for real-time 250-class ASL recognition. It captures the
webcam locally, streams JPEG frames to the FastAPI backend over a WebSocket and
renders predictions, sentence accumulation, multilingual translation and
text-to-speech.

## Stack

React 18 · Vite · Tailwind CSS · Framer Motion · React Router · Axios ·
React Hot Toast · Lucide React

## Run

```bash
npm install
npm run dev       # http://localhost:3000
npm run build     # -> dist/
npm run preview
```

## Configuration

`.env` (see `.env.example`):

```env
VITE_API_BASE_URL=http://localhost:8000
VITE_APP_NAME=SignSpeak AI
# optional: VITE_WS_BASE_URL=wss://your-backend.onrender.com
```

## Pages

1. **Landing** — hero, features and how-it-works with scroll-triggered animations.
2. **Detection** — browser webcam preview, start/stop, live sign + confidence,
   top-5 predictions, recognized-text editor and translation.
3. **Feedback** — public feedback form.

No login or registration: every page is public.

## Design

Glassmorphism cards, dark theme, orange/coral gradients, animated background and
Framer Motion micro-interactions. New scroll animations use `whileInView` with
`once: true`, and all motion is disabled when the user prefers reduced motion.

## Detection flow

`hooks/useDetectionSocket.js`:

1. `getUserMedia` → `<video>` preview (displayed mirrored via CSS).
2. `POST /detection/session` → single-use ticket.
3. WebSocket `/ws/detection?ticket=…`.
4. Canvas frame capture every 70 ms → `socket.send(blob)`.
5. Server events update the sign, top-5 list, sentence and buffer progress.
6. **Stop** closes the socket and releases the camera tracks.

## API usage

* `POST /detection/session`
* `WS /ws/detection`
* `POST /translate` `{ text, language }`
* `POST /feedback` `{ feedback }`
* `GET /health`

## Deploy (Vercel)

Root directory `frontend`, build `npm run build`, output `dist`, and set
`VITE_API_BASE_URL` to the Render backend URL. See `DEPLOYMENT.md`.
