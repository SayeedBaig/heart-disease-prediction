from sqlalchemy.orm import Session

from api.models.prediction import Prediction


class PredictionRepository:

    def __init__(self, db: Session) -> None:
        self.db = db

    def save(self, patient_db_id: int, prediction: dict) -> Prediction:
        """Persist a new prediction record and return it."""
        pred = prediction.get("prediction", {})
        clin = pred.get("clinical", {})
        ecg = pred.get("ecg", {})
        echo = pred.get("echo", {})
        fusion = pred.get("fusion", {})
        rag = pred.get("rag", {})

        # Do not save predictions if no valid modalities were available
        if fusion.get("status") == "unavailable" or fusion.get("final_level") == "Unknown":
            raise ValueError("Cannot persist prediction: no valid modality outputs available.")

        prediction_db = Prediction(
            patient_id=patient_db_id,
            clinical_level=clin.get("level") or "N/A",
            clinical_score=float(clin.get("score") or 0.0),
            ecg_level=ecg.get("level") or "N/A",
            ecg_score=float(ecg.get("score") or 0.0),
            echo_level=echo.get("level") or "N/A",
            echo_score=float(echo.get("score") or 0.0),
            risk_level=fusion.get("final_level", "Unknown"),
            risk_percentage=float(fusion.get("normalized_fusion_score", fusion.get("risk_percentage", 0.0))),
            confidence=float(fusion.get("weighted_confidence", 0.0)),
            rag_explanation=rag.get("explanation", ""),
        )

        self.db.add(prediction_db)
        self.db.commit()
        self.db.refresh(prediction_db)

        return prediction_db

    def get_by_patient_id(self, patient_db_id: int) -> list:
        """Return all predictions for a patient, newest first."""
        return (
            self.db.query(Prediction)
            .filter(Prediction.patient_id == patient_db_id)
            .order_by(Prediction.created_at.desc())
            .all()
        )

    def get_by_id(self, prediction_id: int):
        """Return a single prediction by its primary key."""
        return (
            self.db.query(Prediction)
            .filter(Prediction.id == prediction_id)
            .first()
        )