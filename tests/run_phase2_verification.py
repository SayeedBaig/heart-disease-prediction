"""
CardioAI Phase 2 — Comprehensive End-to-End Verification Script
==============================================================
Tests all 8 modality combinations, database operations, auth & roles,
PDF generation, RAG, digital twin, and schema conformity against
the live CardioAI backend.
"""

import os
import sys

# Ensure repository root is in sys.path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import json
import time
import random
import string
import urllib.request
import urllib.error
from datetime import datetime

BASE = "http://127.0.0.1:8000"
RESULTS = {
    "timestamp": datetime.now().isoformat(),
    "base_url": BASE,
    "sections": {}
}

# ---------------------------------------------------------
# HTTP Helpers
# ---------------------------------------------------------
def req(method, path, body=None, token=None):
    url = BASE + path
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    r = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            status = resp.status
            content = resp.read()
            try:
                parsed = json.loads(content)
            except Exception:
                parsed = {"raw_length": len(content), "content_type": resp.headers.get("Content-Type")}
    except urllib.error.HTTPError as e:
        status = e.code
        try:
            parsed = json.loads(e.read())
        except Exception:
            parsed = {"error": str(e)}
    except Exception as ex:
        status = 0
        parsed = {"error": str(ex)}
    return status, parsed

# ---------------------------------------------------------
# Test execution
# ---------------------------------------------------------
def run_all():
    print("=== STARTING CARDIOAI END-TO-END VERIFICATION ===")
    
    # 1. Imports check
    modules_to_check = [
        "echo_module.agent.echo_agent",
        "ecg_module.agent.ecg_agent",
        "clinical_module.agent.clinical_agent",
        "fusion_module.models.fusion_model",
        "fusion_module.rag.rules_engine",
        "api.repositories.prediction_repository",
        "api.schemas.response",
        "api.services.prediction_service",
        "api.routes.predict",
    ]
    import_results = {}
    import importlib
    for mod in modules_to_check:
        try:
            importlib.import_module(mod)
            import_results[mod] = "SUCCESS"
        except Exception as e:
            import_results[mod] = f"FAILED: {e}"
    RESULTS["sections"]["1_imports"] = import_results
    print(f"Imports check: {sum(1 for v in import_results.values() if v == 'SUCCESS')}/{len(modules_to_check)} passed")

    # 2. Registration & Authentication
    suffix = ''.join(random.choices(string.digits, k=6))
    patient_email = f"synth_patient_{suffix}@gmail.com"
    patient_pass = "CardioSecure!2026"
    patient_name = f"Verification Patient {suffix}"
    
    # Schema requires: full_name, email, password, phone, gender, date_of_birth
    s_reg, b_reg = req("POST", "/patients/register", {
        "full_name": patient_name,
        "email": patient_email,
        "password": patient_pass,
        "phone": f"+15550{suffix}",
        "gender": "Male",
        "date_of_birth": "1972-05-14"
    })
    print(f"Patient registration: HTTP {s_reg}, response: {b_reg}")
    
    s_login, b_login = req("POST", "/patients/login", {
        "email": patient_email,
        "password": patient_pass
    })
    patient_token = b_login.get("access_token")
    patient_public_id = b_reg.get("patient_id")
    patient_db_id = b_reg.get("id")
    print(f"Patient login: HTTP {s_login}, Public ID: {patient_public_id}, DB ID: {patient_db_id}")
    
    RESULTS["sections"]["2_auth"] = {
        "registration_status": s_reg,
        "registration_response": b_reg,
        "login_status": s_login,
        "patient_public_id": patient_public_id,
        "patient_db_id": patient_db_id
    }

    # Also register a doctor to test doctor endpoints
    doc_email = f"synth_doctor_{suffix}@gmail.com"
    doc_pass = "DoctorSecure!2026"
    s_doc_reg, b_doc_reg = req("POST", "/doctors/register", {
        "full_name": f"Dr. Verifier {suffix}",
        "email": doc_email,
        "password": doc_pass,
        "specialization": "Cardiology",
        "hospital": "City Heart Center"
    })
    s_doc_log, b_doc_log = req("POST", "/doctors/login", {
        "email": doc_email,
        "password": doc_pass
    })
    doctor_token = b_doc_log.get("access_token")
    print(f"Doctor registration: HTTP {s_doc_reg}, Login: HTTP {s_doc_log}")
    RESULTS["sections"]["2_doctor_auth"] = {
        "doc_registration_status": s_doc_reg,
        "doc_login_status": s_doc_log,
        "doctor_token_present": bool(doctor_token)
    }

    # Valid synthetic clinical vitals
    valid_clinical = {
        "age": 54,
        "gender": 2,
        "height": 172.0,
        "weight": 78.0,
        "ap_hi": 145,
        "ap_lo": 92,
        "cholesterol": 2,
        "gluc": 1,
        "smoke": 0,
        "alco": 0,
        "active": 1,
        "patient_id": patient_public_id
    }
    
    # Path to sample ECG and Echo files
    ecg_csv_path = os.path.join(REPO_ROOT, "data", "ecg_samples", "sample_ecg.csv")
    echo_avi_path = os.path.join(REPO_ROOT, "data", "echo_samples", "test1.avi")
    print(f"Sample ECG exists: {os.path.exists(ecg_csv_path)} ({ecg_csv_path})")
    print(f"Sample Echo exists: {os.path.exists(echo_avi_path)} ({echo_avi_path})")

    # 3. Modality Testing (All 8 Cases)
    # 1. Clinical + ECG + Echo
    # 2. Clinical + ECG
    # 3. Clinical + Echo
    # 4. ECG + Echo, if supported
    # 5. Clinical only
    # 6. ECG only, if supported
    # 7. Echo only, if supported
    # 8. No modalities
    
    modality_tests = {}

    # Case 1: Clinical + ECG + Echo (Full valid modalities)
    print("\n--- Test 1: Clinical + ECG + Echo ---")
    c1_payload = {**valid_clinical, "ecg_path": ecg_csv_path, "echo_path": echo_avi_path}
    s1, b1 = req("POST", "/predict", c1_payload, token=patient_token)
    modality_tests["1_Clinical_ECG_Echo"] = summarize_prediction(s1, b1)
    c1_pred_id = b1.get("prediction_id")

    # Case 2: Clinical + ECG (Echo omitted)
    print("--- Test 2: Clinical + ECG ---")
    c2_payload = {**valid_clinical, "ecg_path": ecg_csv_path}
    s2, b2 = req("POST", "/predict", c2_payload, token=patient_token)
    modality_tests["2_Clinical_ECG"] = summarize_prediction(s2, b2)

    # Case 3: Clinical + Echo (ECG omitted)
    print("--- Test 3: Clinical + Echo ---")
    c3_payload = {**valid_clinical, "echo_path": echo_avi_path}
    s3, b3 = req("POST", "/predict", c3_payload, token=patient_token)
    modality_tests["3_Clinical_Echo"] = summarize_prediction(s3, b3)

    # Case 4: ECG + Echo (Clinical vitals omitted / unsupported at API schema level)
    print("--- Test 4: ECG + Echo ---")
    c4_payload = {"patient_id": patient_public_id, "ecg_path": ecg_csv_path, "echo_path": echo_avi_path}
    s4, b4 = req("POST", "/predict", c4_payload, token=patient_token)
    modality_tests["4_ECG_Echo"] = summarize_prediction(s4, b4)

    # Case 5: Clinical only (ECG & Echo omitted)
    print("--- Test 5: Clinical only ---")
    c5_payload = {**valid_clinical}
    s5, b5 = req("POST", "/predict", c5_payload, token=patient_token)
    modality_tests["5_Clinical_only"] = summarize_prediction(s5, b5)

    # Case 6: ECG only (Clinical vitals omitted)
    print("--- Test 6: ECG only ---")
    c6_payload = {"patient_id": patient_public_id, "ecg_path": ecg_csv_path}
    s6, b6 = req("POST", "/predict", c6_payload, token=patient_token)
    modality_tests["6_ECG_only"] = summarize_prediction(s6, b6)

    # Case 7: Echo only (Clinical vitals omitted)
    print("--- Test 7: Echo only ---")
    c7_payload = {"patient_id": patient_public_id, "echo_path": echo_avi_path}
    s7, b7 = req("POST", "/predict", c7_payload, token=patient_token)
    modality_tests["7_Echo_only"] = summarize_prediction(s7, b7)

    # Case 8: No modalities (empty body or only patient_id)
    print("--- Test 8: No modalities ---")
    c8_payload = {"patient_id": patient_public_id}
    s8, b8 = req("POST", "/predict", c8_payload, token=patient_token)
    modality_tests["8_No_modalities"] = summarize_prediction(s8, b8)

    # Case 9: Clinical with failed ECG & failed Echo (invalid file paths)
    print("--- Test 9: Clinical with failed ECG + failed Echo ---")
    c9_payload = {**valid_clinical, "ecg_path": "invalid_missing.csv", "echo_path": "invalid_missing.avi"}
    s9, b9 = req("POST", "/predict", c9_payload, token=patient_token)
    modality_tests["9_Clinical_with_failed_ECG_and_Echo"] = summarize_prediction(s9, b9)

    RESULTS["sections"]["3_modality_tests"] = modality_tests
    print("Modality tests completed.")

    # 4. Database Verification
    from api.database.session import SessionLocal
    from api.models.prediction import Prediction
    from api.models.patient import Patient
    
    db = SessionLocal()
    db_tests = {}
    try:
        p_row = db.query(Patient).filter(Patient.patient_id == patient_public_id).first()
        db_tests["patient_found"] = bool(p_row)
        db_tests["patient_id"] = p_row.patient_id if p_row else None

        # Check predictions for this patient
        preds = db.query(Prediction).filter(Prediction.patient_id == p_row.id).all() if p_row else []
        db_tests["prediction_records_count"] = len(preds)
        db_tests["prediction_records"] = [
            {
                "id": p.id,
                "risk_level": p.risk_level,
                "risk_percentage": p.risk_percentage,
                "confidence": p.confidence,
                "clinical_level": p.clinical_level,
                "ecg_level": p.ecg_level,
                "echo_level": p.echo_level,
                "created_at": str(p.created_at)
            }
            for p in preds
        ]
        # Verify invalid / no modalities did not create misleading prediction records
        db_tests["no_unknown_predictions_persisted"] = not any(p.risk_level == "Unknown" for p in preds)
    finally:
        db.close()
    
    RESULTS["sections"]["4_database_verification"] = db_tests
    print(f"Database verification: found {db_tests.get('prediction_records_count')} prediction records.")

    # 5. Regression & Feature Verification
    regression = {}
    # 5.1 Patient profile retrieval
    s_me, b_me = req("GET", "/patients/me", token=patient_token)
    regression["patient_me"] = {"status": s_me, "full_name": b_me.get("full_name")}

    # 5.2 Patient prediction history
    s_hist, b_hist = req("GET", f"/patients/{patient_public_id}/predictions", token=patient_token)
    regression["patient_predictions_history"] = {
        "status": s_hist,
        "total_predictions": b_hist.get("total_predictions") if isinstance(b_hist, dict) else None,
        "item_count": len(b_hist.get("predictions", [])) if isinstance(b_hist, dict) else None
    }

    # 5.3 PDF generation
    if c1_pred_id:
        s_pdf, b_pdf = req("GET", f"/reports/{c1_pred_id}/patient/pdf", token=patient_token)
        regression["patient_pdf_generation"] = {
            "status": s_pdf,
            "content_type": b_pdf.get("content_type"),
            "pdf_byte_length": b_pdf.get("raw_length")
        }
        if doctor_token:
            s_doc_pdf, b_doc_pdf = req("GET", f"/reports/{c1_pred_id}/doctor/pdf", token=doctor_token)
            regression["doctor_pdf_generation"] = {
                "status": s_doc_pdf,
                "content_type": b_doc_pdf.get("content_type"),
                "pdf_byte_length": b_doc_pdf.get("raw_length")
            }
    else:
        regression["pdf_generation"] = "Skipped (no prediction ID)"

    # 5.4 RAG Query
    s_rag, b_rag = req("POST", "/rag/query", {"query": "What does a high cholesterol level indicate for heart disease?"}, token=patient_token)
    regression["rag_query"] = {
        "status": s_rag,
        "has_answer": bool(b_rag.get("answer") or b_rag.get("response") or b_rag.get("explanation")),
        "raw_keys": list(b_rag.keys()) if isinstance(b_rag, dict) else str(b_rag)[:100]
    }

    # 5.5 Digital Twin
    s_dt, b_dt = req("GET", f"/digital-twin/patient/{patient_public_id}", token=patient_token)
    regression["digital_twin_endpoint"] = {
        "status": s_dt,
        "response_summary": str(b_dt)[:200]
    }

    # 5.6 Response Schema Verification
    REQUIRED_TOP_KEYS = {"prediction", "explanation", "digital_twin"}
    REQUIRED_FUSION_KEYS = {
        "final_level", "risk_percentage", "normalized_fusion_score",
        "fused_score", "weighted_confidence", "modality_coverage",
        "available_modalities", "missing_modalities", "failed_modalities", "status"
    }
    c1_fusion = b1.get("prediction", {}).get("fusion", {})
    regression["schema_verification"] = {
        "top_keys_present": all(k in b1 for k in REQUIRED_TOP_KEYS),
        "fusion_keys_present": all(k in c1_fusion for k in REQUIRED_FUSION_KEYS),
        "risk_percentage_equals_normalized_fusion_score": c1_fusion.get("risk_percentage") == c1_fusion.get("normalized_fusion_score")
    }

    RESULTS["sections"]["5_regression_verification"] = regression
    print("Regression tests completed.")

    # Write results to file
    out_file = os.path.join(REPO_ROOT, "tests", "verification_e2e_output.json")
    with open(out_file, "w") as f:
        json.dump(RESULTS, f, indent=2)
    print(f"All results written to {out_file}")

def summarize_prediction(status, body):
    if not isinstance(body, dict):
        return {"http_status": status, "raw": str(body)[:200]}
    
    pred = body.get("prediction", {})
    fusion = pred.get("fusion", {})
    clinical = pred.get("clinical", {})
    ecg = pred.get("ecg", {})
    echo = pred.get("echo", {})
    
    return {
        "http_status": status,
        "prediction_id": body.get("prediction_id"),
        "diagnosis_id": str(body.get("diagnosis_id")) if body.get("diagnosis_id") else None,
        "included_modalities": fusion.get("available_modalities"),
        "missing_modalities": fusion.get("missing_modalities"),
        "failed_modalities": fusion.get("failed_modalities"),
        "final_risk_level": fusion.get("final_level"),
        "normalized_fusion_score": fusion.get("normalized_fusion_score"),
        "risk_percentage": fusion.get("risk_percentage"),
        "weighted_confidence": fusion.get("weighted_confidence"),
        "modality_coverage": fusion.get("modality_coverage"),
        "status": fusion.get("status"),
        "modality_details": {
            "clinical": {"level": clinical.get("level"), "score": clinical.get("score"), "status": clinical.get("status")},
            "ecg": {"level": ecg.get("level"), "score": ecg.get("score"), "status": ecg.get("status")},
            "echo": {"level": echo.get("level"), "score": echo.get("score"), "status": echo.get("status")},
        },
        "errors": body.get("errors") or body.get("detail")
    }

if __name__ == "__main__":
    run_all()
