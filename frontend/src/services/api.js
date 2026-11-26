import axios from 'axios';
import { API_BASE_URL, WS_BASE_URL } from '../utils/constants';

const api = axios.create({
    baseURL: API_BASE_URL,
    headers: {
        'Content-Type': 'application/json',
    },
    timeout: 20000,
});

// Detection API - the browser captures the webcam and streams frames over a
// WebSocket; the backend only issues the short-lived session ticket.
export const detectionAPI = {
    createSession: () => api.post('/detection/session'),
    status: () => api.get('/detection/status'),
    health: () => api.get('/health'),
};

// Translation API
export const translationAPI = {
    translate: (text, language) =>
        api.post('/translate', { text, language }),
};

// Feedback API (public)
export const feedbackAPI = {
    submit: (feedback) =>
        api.post('/feedback', { feedback }),
};

/**
 * Build the WebSocket URL for a detection session ticket.
 * http(s)://host  ->  ws(s)://host/ws/detection?ticket=...
 */
export const buildWebSocketUrl = (ticket) => {
    const base = WS_BASE_URL.replace(/\/$/, '');
    const wsBase = base.replace(/^http/i, 'ws');
    return `${wsBase}/ws/detection?ticket=${encodeURIComponent(ticket)}`;
};

export default api;
