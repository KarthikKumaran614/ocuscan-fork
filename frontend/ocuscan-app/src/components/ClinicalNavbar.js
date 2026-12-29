import React from 'react';
import { useNavigate } from 'react-router-dom';

function ClinicalNavbar({ onFastDemo }) {
  const navigate = useNavigate();

  return (
    <header className="clinical-navbar">
      <div className="nav-brand" onClick={() => navigate('/')}>
        <div className="brand-icon">👁</div>
        <div>
          <span className="brand-title">OCUSCAN</span>
          <span className="brand-tag">v2.4 CLINICAL</span>
        </div>
      </div>

      <div className="nav-center-links">
        <button className="nav-link-btn" onClick={() => navigate('/')}>
          Overview
        </button>
        <button className="nav-link-btn" onClick={() => navigate('/history')}>
          📋 Patient Archive
        </button>
        <button className="nav-link-btn" onClick={() => navigate('/capture')}>
          + New Triage
        </button>
      </div>

      <div className="nav-status">
        <div className="status-indicator">
          <span className="pulse-dot"></span>
          <span>AI Engine: <strong>Active (EfficientNet-B4 + SQLite)</strong></span>
        </div>
        {onFastDemo && (
          <button
            className="nav-btn-demo"
            onClick={onFastDemo}
            title="Preload simulated pathological case for instant live pitching"
          >
            ⚡ Fast Demo Mode
          </button>
        )}
      </div>
    </header>
  );
}

export default ClinicalNavbar;
