export const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';
export const WS_BASE_URL = import.meta.env.VITE_WS_BASE_URL || API_BASE_URL;
export const APP_NAME = import.meta.env.VITE_APP_NAME || 'SignSpeak AI';

export const ROUTES = {
    HOME: '/',
    DETECTION: '/detection',
    FEEDBACK: '/feedback',
};

export const SUPPORTED_LANGUAGES = [
    { code: 'hindi', label: 'Hindi', flag: '🇮🇳' },
    { code: 'kannada', label: 'Kannada', flag: '🇮🇳' },
    { code: 'malayalam', label: 'Malayalam', flag: '🇮🇳' },
];

// Detection capture settings (browser side)
export const CAPTURE_INTERVAL_MS = 70; // ~14 FPS sent to the backend
export const FRAME_WIDTH = 640;
export const FRAME_HEIGHT = 480;
export const JPEG_QUALITY = 0.7;
