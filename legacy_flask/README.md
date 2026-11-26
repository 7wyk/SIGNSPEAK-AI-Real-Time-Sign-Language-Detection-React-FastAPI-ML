# Archived Flask-era files (not used)

The original project was a single-file Flask app with an embedded frontend and a
scikit-learn pickle classifier. It has been fully replaced by `backend/` (FastAPI)
and `frontend/` (React + Vite). These files are kept for reference only:

| File | What it was |
|------|-------------|
| `app.py.bak` | Original Flask application (routes, JWT auth, OpenCV webcam loop, MJPEG stream). |
| `requirements_flask_root.txt` | Root-level Flask/pickle requirements. |
| `package_root_legacy.json` / `package-lock_root_legacy.json` | Stray root npm files (Tailwind v4) unrelated to `frontend/`. |
| `templates/` | Flask HTML templates. |
| `feedback_root_legacy.json` | Feedback file from the Flask era (the API now writes to `backend/feedback.json`). |

Nothing in the running application imports or serves these files. Deleting this
directory has no effect on SignSpeak AI.
