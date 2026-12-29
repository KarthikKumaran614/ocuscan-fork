import { render, screen, fireEvent } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import Results from './Results';

const risk = (score, label, pct) => ({
  score, label, score_type: 'risk_factor_burden',
  explanation: 'This index counts recorded risk factors; it is not a 10-year risk and not an AI prediction.',
  factors: [{ factor: 'Diabetes', points: 14 }],
  missing_inputs: ['height/weight (BMI)'],
  model_output: { percent: pct, calibrated: false, inputs_used: ['left fundus photo', 'right fundus photo', 'age', 'sex (male)'], note: 'Raw output; uncalibrated.' },
});

beforeEach(() => {
  window.ocuScanResults = {
    triage_summary: { badge: 'MODERATE', overall_status: 'SPECIALIST REFERRAL RECOMMENDED' },
    systemic_risk: { heart_risk: risk(54, 'HIGH', 3.28), kidney_risk: risk(20, 'LOW', 26.29) },
    ophthalmic_diagnoses: { diabetic_retinopathy: {}, glaucoma: {}, hypertensive_retinopathy: {} },
    biomarkers: [], lesion_breakdown: {}, metadata: {},
    visual_layers: { raw_fundus: 'data:image/png;base64,AAA', gradcam_heart: 'data:image/png;base64,HL', gradcam_heart_right: 'data:image/png;base64,HR' },
  };
});

test('systemic cards show the rule-based index, its factors and the uncalibrated model output, with no AUC claim', () => {
  render(<MemoryRouter><Results /></MemoryRouter>);
  fireEvent.click(screen.getByText(/Systemic/i));
  expect(screen.getAllByText(/RISK-FACTOR BURDEN/).length).toBe(2);
  expect(screen.getAllByText('Diabetes: +14').length).toBe(2);
  expect(screen.getByText('3.28%')).toBeInTheDocument();
  expect(screen.getAllByText(/uncalibrated/).length).toBeGreaterThan(0);
  expect(screen.queryByText(/ROC-AUC/)).not.toBeInTheDocument();
  expect(screen.queryByText(/Accuracy/)).not.toBeInTheDocument();
});

test('heatmap viewer switches between eyes', () => {
  render(<MemoryRouter><Results /></MemoryRouter>);
  fireEvent.click(screen.getByText(/Inspector|Visual|Image/i, { selector: 'button' }));
  fireEvent.click(screen.getByText(/AI Heatmap/));
  expect(screen.getByRole('img')).toHaveAttribute('src', 'data:image/png;base64,HL');
  fireEvent.click(screen.getByText('Right eye (OD)'));
  expect(screen.getByRole('img')).toHaveAttribute('src', 'data:image/png;base64,HR');
  fireEvent.click(screen.getByText('Kidney output'));
  expect(screen.getByText(/not available/)).toBeInTheDocument();
});
