import { useEffect, useState } from "react";
import { getPatientPredictions } from "../services/portalService";

export default function usePatientHistory(patientId, refreshKey) {
  const [result, setResult] = useState(null);

  useEffect(() => {
    if (!patientId) return undefined;
    let active = true;
    getPatientPredictions(patientId)
      .then((data) => {
        if (!active) return;
        const predictions = Array.isArray(data?.predictions) ? data.predictions : [];
        setResult({ patientId, refreshKey, predictions: [...predictions].sort((a, b) => new Date(b.created_at) - new Date(a.created_at)), error: "" });
      })
      .catch(() => {
        if (active) setResult({ patientId, refreshKey, predictions: [], error: "Unable to load your predictions and reports. Please try again later." });
      });
    return () => { active = false; };
  }, [patientId, refreshKey]);

  const current = result?.patientId === patientId && result?.refreshKey === refreshKey ? result : null;
  return { predictions: current?.predictions || [], error: current?.error || "", loading: Boolean(patientId && !current) };
}
