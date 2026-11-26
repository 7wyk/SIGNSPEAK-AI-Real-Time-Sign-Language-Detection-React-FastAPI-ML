# Archived legacy code (not imported by the application)

These files are kept for reference only. Nothing in `app/` imports them, and they are
not installed as dependencies.

| File | Origin | Why archived |
|------|--------|--------------|
| `detection_service_legacy.py` | `app/services/detection_service.py` | Old server-side webcam pipeline: `cv2.VideoCapture(0)`, MJPEG streaming and the `body_language.pkl` scikit-learn classifier. Replaced by the browser-webcam + WebSocket + ASL Transformer pipeline. Not usable on Render, which has no camera. |
| `requirements_legacy.txt` | `backend/requirements.txt` | Old Flask/pickle-era dependency set (PyJWT, passlib, googletrans with httpx 0.13.3, scikit-learn, pandas). |
| `auth_route_legacy.py` | `app/routes/auth.py` | `/register` and `/login` JWT endpoints. Authentication was removed from the product entirely. |
| `user_service_legacy.py` | `app/services/user_service.py` | `users.json` account store with bcrypt hashing. |
| `security_legacy.py` | `app/security.py` | JWT creation/verification and password hashing. |
| `dependencies_legacy.py` | `app/dependencies.py` | `get_current_user` bearer-token dependency. |
| `users.json.bak` | repository root `users.json` | Old plaintext/bcrypt user store. Delete if you do not need the historical records; it contains no live credentials for the new app. |
| `body_language.pkl.bak` | repository root `body_language.pkl` | Old 168-feature scikit-learn classifier. **Not** used for recognition any more. |
| `ASL_TRANSLATOR_LICENSE.txt` | `ASL-translator-main/LICENSE` | Licence of the upstream project the pretrained model and feature extraction come from. Also copied to `app/ml/asl_transformer/LICENSE.ASL-translator`. |

If you are certain you will not need them, the whole `legacy/` directory can be
deleted without affecting the application.
