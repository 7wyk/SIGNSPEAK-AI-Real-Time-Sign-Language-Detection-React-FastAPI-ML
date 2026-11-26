import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import { Toaster } from 'react-hot-toast';
import Layout from './components/layout/Layout';
import Landing from './pages/Landing';
import Detection from './pages/Detection';
import Feedback from './pages/Feedback';
import { ROUTES } from './utils/constants';

function App() {
    return (
        <Router>
            <Layout>
                <Routes>
                    <Route path={ROUTES.HOME} element={<Landing />} />
                    <Route path={ROUTES.DETECTION} element={<Detection />} />
                    <Route path={ROUTES.FEEDBACK} element={<Feedback />} />
                </Routes>
            </Layout>

            <Toaster
                position="top-right"
                toastOptions={{
                    duration: 4000,
                    style: {
                        background: 'rgba(255, 255, 255, 0.1)',
                        backdropFilter: 'blur(20px)',
                        color: '#fff',
                        border: '1px solid rgba(255, 255, 255, 0.1)',
                    },
                    success: {
                        iconTheme: {
                            primary: '#ff6b4a',
                            secondary: '#fff',
                        },
                    },
                }}
            />
        </Router>
    );
}

export default App;
