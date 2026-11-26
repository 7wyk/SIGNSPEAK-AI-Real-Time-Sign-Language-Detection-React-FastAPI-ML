import { useCallback, useEffect, useRef, useState } from 'react';
import { buildWebSocketUrl, detectionAPI } from '../services/api';
import {
    CAPTURE_INTERVAL_MS,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    JPEG_QUALITY,
} from '../utils/constants';

/**
 * Browser-side detection pipeline.
 *
 * - Requests webcam permission with getUserMedia (local video only).
 * - Captures frames with a canvas and sends JPEG blobs over the WebSocket.
 * - Receives prediction/sentence events from the backend.
 *
 * Frames are never stored; they are re-encoded and streamed for recognition.
 */

/** Turn a getUserMedia rejection into an instruction the user can act on. */
const CAMERA_START_TIMEOUT_MS = 25000;

const describeCameraError = (err) => {
    const name = err?.name || '';
    if (name === 'CameraStartTimeout') {
        return (
            'The camera did not start in time. Check for a camera permission prompt in the ' +
            'browser (lock icon in the address bar), allow it, then click Start Detection again.'
        );
    }
    if (name === 'NotAllowedError' || name === 'SecurityError') {
        return 'Camera permission was denied. Allow camera access for this site and try again.';
    }
    if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
        return (
            'No camera was found for this browser. Check that a webcam is connected and that ' +
            'Settings > Privacy & security > Camera is enabled for desktop apps, then try again.'
        );
    }
    if (name === 'NotReadableError' || name === 'TrackStartError') {
        return 'The camera is already in use by another app. Close it (Zoom, Teams, Camera) and try again.';
    }
    if (name === 'OverconstrainedError') {
        return 'The selected camera does not support the requested resolution. Pick another camera and try again.';
    }
    if (name === 'AbortError') {
        return 'The camera stopped responding. Reconnect it and try again.';
    }
    return err?.message || 'Could not start detection';
};

/**
 * Never leave the UI stuck on "Loading" when a permission prompt is ignored.
 */
const withCameraTimeout = (promise) => {
    let timer;
    const timeout = new Promise((_, reject) => {
        timer = setTimeout(() => {
            reject(Object.assign(new Error('Camera start timed out'), { name: 'CameraStartTimeout' }));
        }, CAMERA_START_TIMEOUT_MS);
    });
    return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
};

const baseVideoConstraints = {
    width: { ideal: FRAME_WIDTH },
    height: { ideal: FRAME_HEIGHT },
};

/**
 * Ask for a stream, degrading the constraints instead of failing outright.
 * Some drivers report no device at all when `facingMode` is present, so the
 * plain `video: true` attempt is the safety net.
 */
const requestCameraStream = async (deviceId) => {
    const attempts = [];

    if (deviceId) {
        attempts.push({ video: { ...baseVideoConstraints, deviceId: { exact: deviceId } }, audio: false });
    }
    attempts.push({ video: { ...baseVideoConstraints, facingMode: 'user' }, audio: false });
    attempts.push({ video: baseVideoConstraints, audio: false });
    attempts.push({ video: true, audio: false });

    let lastError;
    for (const constraints of attempts) {
        try {
            return await navigator.mediaDevices.getUserMedia(constraints);
        } catch (err) {
            lastError = err;
            // A denial is final; retrying with looser constraints cannot help.
            if (err?.name === 'NotAllowedError' || err?.name === 'SecurityError') throw err;
        }
    }
    throw lastError;
};
export const useDetectionSocket = () => {
    const videoRef = useRef(null);
    const streamRef = useRef(null);
    const socketRef = useRef(null);
    const canvasRef = useRef(null);
    const timerRef = useRef(null);
    const busyRef = useRef(false);
    const activeRef = useRef(false);

    const [active, setActive] = useState(false);
    const [connecting, setConnecting] = useState(false);
    const [ready, setReady] = useState(false);
    const [status, setStatus] = useState('idle');
    const [sign, setSign] = useState('');
    const [confidence, setConfidence] = useState(0);
    const [top, setTop] = useState([]);
    const [sentence, setSentence] = useState('');
    const [bufferFill, setBufferFill] = useState(0);
    const [accepted, setAccepted] = useState(null);
    const [error, setError] = useState('');
    const [cameras, setCameras] = useState([]);
    const [selectedDeviceId, setSelectedDeviceId] = useState('');

    const refreshCameras = useCallback(async () => {
        if (!navigator.mediaDevices?.enumerateDevices) return [];
        try {
            const devices = await navigator.mediaDevices.enumerateDevices();
            const videoInputs = devices.filter((device) => device.kind === 'videoinput');
            setCameras(videoInputs);
            return videoInputs;
        } catch {
            return [];
        }
    }, []);

    const stopCaptureLoop = useCallback(() => {
        if (timerRef.current) {
            clearInterval(timerRef.current);
            timerRef.current = null;
        }
    }, []);

    const releaseMedia = useCallback(() => {
        stopCaptureLoop();
        if (streamRef.current) {
            streamRef.current.getTracks().forEach((track) => track.stop());
            streamRef.current = null;
        }
        if (videoRef.current) {
            videoRef.current.srcObject = null;
        }
    }, [stopCaptureLoop]);

    const closeSocket = useCallback(() => {
        const socket = socketRef.current;
        socketRef.current = null;
        if (socket && (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING)) {
            socket.close();
        }
    }, []);

    const sendControl = useCallback((action, text) => {
        const socket = socketRef.current;
        if (!socket || socket.readyState !== WebSocket.OPEN) return;
        socket.send(JSON.stringify(text === undefined ? { action } : { action, text }));
    }, []);

    const handleMessage = useCallback((event) => {
        let payload;
        try {
            payload = JSON.parse(event.data);
        } catch {
            return;
        }

        if (payload.type === 'ready') {
            setReady(true);
            setStatus('no_hand');
            return;
        }
        if (payload.type === 'error') {
            setError(payload.message || 'Detection error');
            return;
        }
        if (payload.type === 'sentence') {
            setSentence(payload.sentence || '');
            if (typeof payload.buffer_fill === 'number') setBufferFill(payload.buffer_fill);
            return;
        }
        if (payload.type === 'prediction') {
            setStatus(payload.status || 'no_hand');
            setSign(payload.sign || '');
            setConfidence(payload.confidence || 0);
            setTop(payload.top || []);
            setSentence(payload.sentence || '');
            setBufferFill(payload.buffer_fill || 0);
            if (payload.accepted) {
                setAccepted({ word: payload.accepted, id: Date.now() });
            }
        }
    }, []);

    const captureFrame = useCallback(() => {
        const video = videoRef.current;
        const socket = socketRef.current;
        if (!video || !socket || socket.readyState !== WebSocket.OPEN) return;
        if (!video.videoWidth || busyRef.current) return;

        if (!canvasRef.current) {
            canvasRef.current = document.createElement('canvas');
        }
        const canvas = canvasRef.current;
        canvas.width = FRAME_WIDTH;
        canvas.height = FRAME_HEIGHT;

        const context = canvas.getContext('2d');
        if (!context) return;
        context.drawImage(video, 0, 0, canvas.width, canvas.height);

        busyRef.current = true;
        canvas.toBlob(
            (blob) => {
                busyRef.current = false;
                if (!blob || !socketRef.current || socketRef.current.readyState !== WebSocket.OPEN) return;
                socketRef.current.send(blob);
            },
            'image/jpeg',
            JPEG_QUALITY,
        );
    }, []);

    const stop = useCallback(() => {
        activeRef.current = false;
        stopCaptureLoop();
        closeSocket();
        releaseMedia();
        setActive(false);
        setConnecting(false);
        setReady(false);
        setStatus('idle');
        setSign('');
        setConfidence(0);
        setTop([]);
        setBufferFill(0);
        setSentence('');
    }, [closeSocket, releaseMedia, stopCaptureLoop]);

    const start = useCallback(async (deviceId) => {
        if (activeRef.current || connecting) return false;
        setError('');
        setConnecting(true);

        try {
            if (!navigator.mediaDevices?.getUserMedia) {
                throw Object.assign(new Error('Camera access needs HTTPS or localhost.'), {
                    name: window.isSecureContext ? 'NotFoundError' : 'SecurityError',
                });
            }

            const requestedId = deviceId || selectedDeviceId;
            const stream = await withCameraTimeout(requestCameraStream(requestedId));
            streamRef.current = stream;

            // Permission is granted now, so device labels become readable.
            refreshCameras();

            if (videoRef.current) {
                videoRef.current.srcObject = stream;
                await videoRef.current.play().catch(() => {});
            }

            const sessionResponse = await detectionAPI.createSession();
            const ticket = sessionResponse.data.ticket;

            const socket = new WebSocket(buildWebSocketUrl(ticket));
            socket.binaryType = 'arraybuffer';
            socketRef.current = socket;

            socket.onmessage = handleMessage;
            socket.onerror = () => setError('Connection to the recognition server failed');
            socket.onclose = () => {
                if (activeRef.current) {
                    activeRef.current = false;
                    stop();
                    setError('Detection stopped: connection to the server was lost');
                }
            };

            activeRef.current = true;
            setActive(true);
            setStatus('buffering');
            timerRef.current = setInterval(captureFrame, CAPTURE_INTERVAL_MS);
            return true;
        } catch (err) {
            releaseMedia();
            closeSocket();
            activeRef.current = false;
            setActive(false);
            setError(describeCameraError(err));
            return false;
        } finally {
            setConnecting(false);
        }
    }, [
        captureFrame,
        closeSocket,
        connecting,
        handleMessage,
        refreshCameras,
        releaseMedia,
        selectedDeviceId,
        stop,
    ]);

    const clearSentence = useCallback(() => {
        setSentence('');
        sendControl('clear_sentence');
    }, [sendControl]);

    const editSentence = useCallback(
        (text) => {
            setSentence(text);
            sendControl('set_sentence', text);
        },
        [sendControl],
    );

    const addSpace = useCallback(() => sendControl('add_space'), [sendControl]);
    const removeLastWord = useCallback(() => sendControl('remove_last_word'), [sendControl]);
    const resetDetection = useCallback(() => {
        setSign('');
        setTop([]);
        setBufferFill(0);
        sendControl('clear');
    }, [sendControl]);

    // List cameras up front so the user can pick the right one before starting.
    useEffect(() => {
        refreshCameras();
        const mediaDevices = navigator.mediaDevices;
        if (!mediaDevices?.addEventListener) return undefined;
        const onChange = () => refreshCameras();
        mediaDevices.addEventListener('devicechange', onChange);
        return () => mediaDevices.removeEventListener('devicechange', onChange);
    }, [refreshCameras]);

    // Stop the webcam and socket if the component unmounts mid-session.
    useEffect(
        () => () => {
            activeRef.current = false;
            stopCaptureLoop();
            closeSocket();
            releaseMedia();
        },
        [closeSocket, releaseMedia, stopCaptureLoop],
    );

    return {
        videoRef,
        active,
        connecting,
        ready,
        status,
        sign,
        confidence,
        top,
        sentence,
        bufferFill,
        accepted,
        error,
        cameras,
        selectedDeviceId,
        setSelectedDeviceId,
        start,
        stop,
        clearSentence,
        editSentence,
        addSpace,
        removeLastWord,
        resetDetection,
    };
};
