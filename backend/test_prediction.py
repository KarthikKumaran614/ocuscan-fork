import os
import sys
import json
import httpx

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, '..', 'frontend', 'ocuscan-app', 'public', 'samples'))
left_img_path = os.path.join(SAMPLE_DIR, 'sample_dr_left.png')
right_img_path = os.path.join(SAMPLE_DIR, 'sample_dr_right.png')

if not os.path.exists(left_img_path) or not os.path.exists(right_img_path):
    print(f"Error: Sample images not found in {SAMPLE_DIR}")
    sys.exit(1)

files = {
    'left_eye': ('sample_dr_left.png', open(left_img_path, 'rb'), 'image/png'),
    'right_eye': ('sample_dr_right.png', open(right_img_path, 'rb'), 'image/png')
}
data = {
    'age': 62,
    'gender': 'male',
    'smoking': 'former',
    'alcohol': 'occasional',
    'family_history': 'true',
    'diabetes': 'true',
    'blood_pressure': '148/92'
}

print("Connecting to http://127.0.0.1:8000/predict ...")
try:
    with httpx.Client(timeout=60.0) as client:
        resp = client.post('http://127.0.0.1:8000/predict', files=files, data=data)
        print("Status:", resp.status_code)
        if resp.status_code == 200:
            res = resp.json()
            print("\n--- TRIAGE SUMMARY ---")
            print(json.dumps(res.get("triage_summary"), indent=2))
            print("\n--- OPHTHALMIC DIAGNOSES ---")
            print(json.dumps(res.get("ophthalmic_diagnoses"), indent=2))
            print("\n--- SYSTEMIC RISK ---")
            print(json.dumps(res.get("systemic_risk"), indent=2))
            print("\n--- BIOMARKERS ---")
            for b in res.get("biomarkers", []):
                print(f"{b['parameter']}: {b['value']} ({b['status']}) - Ref: {b['reference_range']}")
        else:
            print("Error:", resp.text)
except httpx.ConnectError:
    print("\n[ERROR] Could not connect to http://127.0.0.1:8000.")
    print("Please make sure the backend server is running first by executing:")
    print("   run_backend.bat")
    print("or:")
    print("   cd backend && uvicorn api.main:app --host 127.0.0.1 --port 8000")
except Exception as e:
    print(f"\n[ERROR] An unexpected error occurred: {e}")
