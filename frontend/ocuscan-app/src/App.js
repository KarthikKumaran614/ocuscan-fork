import React from 'react';
import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import Landing from './pages/Landing';
import Capture from './pages/Capture';
import Form from './pages/Form';
import Analysing from './pages/Analysing';
import Results from './pages/Results';
import History from './pages/History';
import './App.css';

function App() {
  return (
    <Router>
      <Routes>
        <Route path="/" element={<Landing />} />
        <Route path="/capture" element={<Capture />} />
        <Route path="/form" element={<Form />} />
        <Route path="/analysing" element={<Analysing />} />
        <Route path="/results" element={<Results />} />
        <Route path="/history" element={<History />} />
      </Routes>
    </Router>
  );
}

export default App;