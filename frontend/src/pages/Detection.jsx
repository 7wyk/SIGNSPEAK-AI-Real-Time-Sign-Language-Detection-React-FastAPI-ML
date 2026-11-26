import { useEffect, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
    Video,
    VideoOff,
    Languages,
    Play,
    Square,
    Trash2,
    CornerDownLeft,
    Undo2,
    RotateCcw,
} from 'lucide-react';
import toast from 'react-hot-toast';
import Button from '../components/ui/Button';
import Card from '../components/ui/Card';
import { translationAPI } from '../services/api';
import { useDetectionSocket } from '../hooks/useDetectionSocket';
import { SUPPORTED_LANGUAGES } from '../utils/constants';

const STATUS_LABELS = {
    idle: 'Camera off',
    no_hand: 'Show your hand to the camera',
    buffering: 'Filling the frame buffer…',
    predicting: 'Recognizing…',
};

const Detection = () => {
    const {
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
    } = useDetectionSocket();

    const [selectedLanguage, setSelectedLanguage] = useState('hindi');
    const [translatedText, setTranslatedText] = useState('');
    const [translating, setTranslating] = useState(false);

    // Text-to-speech
    const speak = (text) => {
        if ('speechSynthesis' in window && text) {
            window.speechSynthesis.cancel();
            const utterance = new SpeechSynthesisUtterance(text);
            utterance.rate = 0.85;
            utterance.pitch = 1;
            utterance.volume = 0.85;
            window.speechSynthesis.speak(utterance);
        }
    };

    // Speak only newly accepted (stable) words, never noisy per-frame output.
    useEffect(() => {
        if (accepted?.word) {
            speak(accepted.word.replace(/_/g, ' '));
        }
    }, [accepted]);

    useEffect(() => {
        if (error) toast.error(error);
    }, [error]);

    const handleStartDetection = async () => {
        setTranslatedText('');
        const started = await start(selectedDeviceId);
        if (started) {
            toast.success('Detection started. Allow camera access if prompted.');
        }
    };

    const handleStopDetection = () => {
        stop();
        setTranslatedText('');
        toast.success('Detection stopped');
    };

    const recognitionText = (sentence || sign).trim();

    const handleTranslate = async () => {
        if (!recognitionText) {
            toast.error('No sign detected yet!');
            return;
        }

        setTranslating(true);
        try {
            const response = await translationAPI.translate(recognitionText, selectedLanguage);
            if (response.data.success) {
                setTranslatedText(response.data.translated_text);
                speak(response.data.translated_text);
                toast.success(`Translated to ${selectedLanguage}!`);
            } else {
                toast.error(response.data.message || 'Translation failed');
            }
        } catch (transactionError) {
            toast.error('Translation failed. Please check your internet connection.');
        } finally {
            setTranslating(false);
        }
    };

    const displaySign = sign ? sign.replace(/_/g, ' ') : '';

    return (
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
            <motion.div
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                className="text-center mb-12"
            >
                <h1 className="text-4xl md:text-5xl font-bold mb-4 text-gradient">
                    Sign Language Detection
                </h1>
                <p className="text-xl text-white/70">
                    Real-time 250-sign ASL recognition using your browser camera
                </p>
            </motion.div>

            {/* Controls */}
            <Card className="mb-8">
                <div className="flex flex-col md:flex-row items-center justify-between gap-4">
                    <div className="flex gap-4">
                        {!active ? (
                            <Button onClick={handleStartDetection} loading={connecting} size="lg">
                                <Play className="mr-2" size={20} />
                                Start Detection
                            </Button>
                        ) : (
                            <Button onClick={handleStopDetection} variant="secondary" size="lg">
                                <Square className="mr-2" size={20} />
                                Stop Detection
                            </Button>
                        )}
                    </div>

                    <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-4 w-full md:w-auto">
                        {cameras.length > 0 && (
                            <select
                                value={selectedDeviceId}
                                onChange={(e) => setSelectedDeviceId(e.target.value)}
                                aria-label="Camera"
                                className="px-4 py-3 bg-white/5 border border-white/10 rounded-xl text-white focus:outline-none focus:ring-2 focus:ring-primary/30 max-w-[16rem]"
                            >
                                <option value="" className="bg-dark-800">
                                    Default camera
                                </option>
                                {cameras.map((camera, index) => (
                                    <option
                                        key={camera.deviceId || index}
                                        value={camera.deviceId}
                                        className="bg-dark-800"
                                    >
                                        {camera.label || `Camera ${index + 1}`}
                                    </option>
                                ))}
                            </select>
                        )}

                        <select
                            value={selectedLanguage}
                            onChange={(e) => setSelectedLanguage(e.target.value)}
                            className="px-4 py-3 bg-white/5 border border-white/10 rounded-xl text-white focus:outline-none focus:ring-2 focus:ring-primary/30"
                        >
                            {SUPPORTED_LANGUAGES.map((lang) => (
                                <option key={lang.code} value={lang.code} className="bg-dark-800">
                                    {lang.flag} {lang.label}
                                </option>
                            ))}
                        </select>

                        <Button
                            onClick={handleTranslate}
                            loading={translating}
                            disabled={!recognitionText}
                            variant="secondary"
                        >
                            <Languages className="mr-2" size={20} />
                            Translate
                        </Button>
                    </div>
                </div>
            </Card>

            {/* Video Feed */}
            <Card className="mb-8">
                {error && (
                    <div
                        role="alert"
                        className="mb-4 flex items-start gap-3 rounded-xl border border-primary/30 bg-primary/10 px-4 py-3 text-sm text-white/80"
                    >
                        <VideoOff size={18} className="mt-0.5 shrink-0 text-primary" />
                        <span>{error}</span>
                    </div>
                )}

                <div className="relative aspect-video bg-dark-800 rounded-xl overflow-hidden">
                    <video
                        ref={videoRef}
                        autoPlay
                        playsInline
                        muted
                        className={`w-full h-full object-cover transition-opacity duration-500 ${
                            active ? 'opacity-100' : 'opacity-0'
                        }`}
                        style={{ transform: 'scaleX(-1)' }}
                    />

                    {!active && (
                        <div className="absolute inset-0 flex flex-col items-center justify-center text-white/40 px-6 text-center">
                            <VideoOff size={64} className="mb-4" />
                            <p className="text-xl">Camera feed will appear here</p>
                            <p className="text-sm mt-2">
                                Your video never leaves the recognition session and is not stored
                            </p>
                            {cameras.length === 0 && (
                                <p className="text-sm mt-3 text-primary/80 max-w-md">
                                    No camera detected yet — connect a webcam and allow camera
                                    access, then click Start Detection again.
                                </p>
                            )}
                        </div>
                    )}

                    {active && (
                        <>
                            <div className="absolute top-4 left-4 glass rounded-xl px-4 py-2 text-sm">
                                <span
                                    className={`inline-block w-2 h-2 rounded-full mr-2 ${
                                        status === 'predicting' ? 'bg-green-400' : 'bg-primary'
                                    }`}
                                />
                                {ready ? STATUS_LABELS[status] || status : 'Connecting…'}
                            </div>

                            {displaySign && (
                                <div className="absolute top-4 right-4 glass rounded-xl px-4 py-2 text-right">
                                    <div className="text-xl font-bold text-gradient">
                                        {displaySign}
                                    </div>
                                    <div className="text-xs text-white/60">
                                        {(confidence * 100).toFixed(0)}% confidence
                                    </div>
                                </div>
                            )}

                            <div className="absolute bottom-0 left-0 right-0 p-4">
                                <div className="flex items-center gap-3">
                                    <div className="flex-1 h-1.5 bg-white/10 rounded-full overflow-hidden">
                                        <motion.div
                                            className="h-full bg-gradient-to-r from-primary to-orange-500"
                                            animate={{ width: `${Math.round(bufferFill * 100)}%` }}
                                            transition={{ duration: 0.3 }}
                                        />
                                    </div>
                                    <span className="text-xs text-white/60">
                                        Buffer {Math.round(bufferFill * 100)}%
                                    </span>
                                </div>
                            </div>
                        </>
                    )}
                </div>
            </Card>

            {/* Results */}
            <div className="grid md:grid-cols-2 gap-8">
                {/* Detected Sign */}
                <Card>
                    <div className="text-center">
                        <div className="flex items-center justify-center gap-2 mb-4">
                            <Video className="text-primary" size={24} />
                            <h3 className="text-2xl font-bold">Detected Sign</h3>
                        </div>

                        <AnimatePresence mode="wait">
                            <motion.div
                                key={displaySign || 'waiting'}
                                initial={{ opacity: 0, scale: 0.9 }}
                                animate={{ opacity: 1, scale: 1 }}
                                exit={{ opacity: 0, scale: 0.9 }}
                                className="min-h-[100px] flex items-center justify-center"
                            >
                                <p className="text-3xl font-bold text-gradient">
                                    {displaySign || 'Waiting for detection...'}
                                </p>
                            </motion.div>
                        </AnimatePresence>

                        {confidence > 0 && (
                            <div className="mt-4">
                                <div className="h-1.5 bg-white/10 rounded-full overflow-hidden">
                                    <div
                                        className="h-full bg-gradient-to-r from-primary to-orange-500 transition-all duration-300"
                                        style={{ width: `${Math.round(confidence * 100)}%` }}
                                    />
                                </div>
                                <p className="text-white/50 text-xs mt-2">
                                    Confidence {(confidence * 100).toFixed(1)}%
                                </p>
                            </div>
                        )}

                        {top.length > 0 && (
                            <div className="mt-5 text-left space-y-2">
                                <p className="text-xs uppercase tracking-wide text-white/40">
                                    Top predictions
                                </p>
                                {top.slice(0, 5).map((item) => (
                                    <div key={item.sign} className="flex items-center gap-3">
                                        <span className="text-sm text-white/70 w-24 shrink-0">
                                            {item.sign.replace(/_/g, ' ')}
                                        </span>
                                        <div className="flex-1 h-1.5 bg-white/10 rounded-full overflow-hidden">
                                            <div
                                                className="h-full bg-white/30"
                                                style={{ width: `${Math.max(item.confidence * 100, 2)}%` }}
                                            />
                                        </div>
                                        <span className="text-xs text-white/40 w-10 text-right">
                                            {(item.confidence * 100).toFixed(0)}%
                                        </span>
                                    </div>
                                ))}
                            </div>
                        )}

                        <p className="text-white/60 text-sm mt-4">
                            Perform ASL signs in front of the camera
                        </p>
                    </div>
                </Card>

                {/* Translation */}
                <Card>
                    <div className="text-center">
                        <div className="flex items-center justify-center gap-2 mb-4">
                            <Languages className="text-green-500" size={24} />
                            <h3 className="text-2xl font-bold">Translation</h3>
                        </div>

                        <AnimatePresence mode="wait">
                            <motion.div
                                key={translatedText || 'empty'}
                                initial={{ opacity: 0, scale: 0.9 }}
                                animate={{ opacity: 1, scale: 1 }}
                                exit={{ opacity: 0, scale: 0.9 }}
                                className="min-h-[100px] flex items-center justify-center"
                            >
                                <p className="text-3xl font-bold bg-gradient-to-r from-green-400 to-emerald-500 bg-clip-text text-transparent">
                                    {translatedText || 'Click translate to see translation'}
                                </p>
                            </motion.div>
                        </AnimatePresence>

                        <p className="text-white/60 text-sm mt-4">
                            Select your preferred language above
                        </p>
                    </div>
                </Card>
            </div>

            {/* Recognized Sentence */}
            <Card className="mt-8">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-4">
                    <h3 className="text-2xl font-bold text-gradient">Recognized Text</h3>
                    <div className="flex flex-wrap gap-2">
                        <Button variant="secondary" size="sm" onClick={addSpace}>
                            <CornerDownLeft className="mr-1" size={16} />
                            Space
                        </Button>
                        <Button variant="secondary" size="sm" onClick={removeLastWord}>
                            <Undo2 className="mr-1" size={16} />
                            Undo Word
                        </Button>
                        <Button variant="secondary" size="sm" onClick={clearSentence}>
                            <Trash2 className="mr-1" size={16} />
                            Clear
                        </Button>
                        <Button variant="secondary" size="sm" onClick={resetDetection}>
                            <RotateCcw className="mr-1" size={16} />
                            Reset Detection
                        </Button>
                    </div>
                </div>

                <textarea
                    value={sentence}
                    onChange={(e) => editSentence(e.target.value)}
                    placeholder="Recognized words will appear here. You can edit this text before translating."
                    rows={3}
                    className="w-full px-4 py-3 bg-white/5 backdrop-blur-xl border border-white/10 rounded-xl text-white placeholder:text-white/40 focus:outline-none focus:ring-2 focus:ring-primary/30 transition-all duration-300 resize-none"
                />

                <p className="text-white/40 text-xs mt-3">
                    Signs are recognized individually and accumulated into words. This is not a
                    grammatical ASL-to-English translation.
                </p>
            </Card>

            {/* Instructions */}
            <Card className="mt-8">
                <h3 className="text-2xl font-bold text-center mb-6 text-gradient">
                    How to Use
                </h3>
                <div className="grid md:grid-cols-3 gap-6">
                    {[
                        {
                            step: '1',
                            title: 'Start Detection',
                            desc: 'Allow camera access to begin streaming frames for recognition',
                        },
                        {
                            step: '2',
                            title: 'Perform Signs',
                            desc: 'Hold a sign steady so the frame buffer fills and the sign stabilizes',
                        },
                        {
                            step: '3',
                            title: 'Get Translation',
                            desc: 'Select a language and translate the recognized text instantly',
                        },
                    ].map((item) => (
                        <div key={item.step} className="text-center">
                            <div className="w-12 h-12 mx-auto mb-3 rounded-full bg-gradient-to-br from-primary to-orange-500 flex items-center justify-center text-2xl font-bold">
                                {item.step}
                            </div>
                            <h4 className="font-bold mb-2">{item.title}</h4>
                            <p className="text-white/60 text-sm">{item.desc}</p>
                        </div>
                    ))}
                </div>
            </Card>
        </div>
    );
};

export default Detection;
