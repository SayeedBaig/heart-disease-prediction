import math


class FusionModel:
    VALID_LEVELS = {"Low", "Medium", "High"}
    CONFIGURED_WEIGHTS = {
        "clinical": 0.4,
        "ecg": 0.3,
        "echo": 0.3,
    }

    def level_to_num(self, level):
        mapping = {
            "Low": 1,
            "Medium": 2,
            "High": 3,
        }
        return mapping.get(level, None)

    def num_to_level(self, score):
        if score < 1.5:
            return "Low"
        if score < 2.5:
            return "Medium"
        return "High"

    def _sanitize_confidence(self, score):
        """
        Validate and clamp confidence to [0.0, 1.0].
        Gracefully handles None, non-numeric values, NaN, and infinity.
        """
        try:
            val = float(score)
            if math.isnan(val) or math.isinf(val):
                return 0.0
            return max(0.0, min(1.0, val))
        except (TypeError, ValueError):
            return 0.0

    def predict(self, echo, ecg, clinical):
        """
        Fuse available and valid modality outputs into a decision-level risk assessment.

        Formula:
            S = sum(w_m * l_m) / sum(w_m)
            normalized_fusion_score = (S / 3) * 100

        Weights are renormalized across available modalities.
        Confidence is calculated separately and is not multiplied by risk category.
        """
        modality_inputs = {
            "clinical": clinical or {},
            "ecg": ecg or {},
            "echo": echo or {},
        }

        available_modalities = []
        missing_modalities = []
        failed_modalities = []

        weighted_levels = []
        weighted_confidences = []
        active_weights = []

        for name, data in modality_inputs.items():
            level = data.get("level")
            raw_score = data.get("score")
            status = data.get("status")

            num_level = self.level_to_num(level)
            # Modality is valid only if it produced a recognizable risk category
            # and is not flagged with an error status.
            is_valid_success = (
                num_level is not None
                and status not in {"model_error", "invalid_input", "validation_error"}
            )

            if is_valid_success:
                weight = self.CONFIGURED_WEIGHTS[name]
                conf = self._sanitize_confidence(raw_score)

                weighted_levels.append(weight * num_level)
                weighted_confidences.append(weight * conf)
                active_weights.append(weight)
                available_modalities.append(name)
            else:
                # Route by explicit status first; fall back to level=None as missing
                if status in {"invalid_input", "model_error", "validation_error"}:
                    failed_modalities.append(name)
                else:
                    # status == "missing" or unrecognised/None status with no level
                    missing_modalities.append(name)

        if not active_weights:
            return {
                "final_level": "Unknown",
                "normalized_fusion_score": 0.0,
                "risk_percentage": 0.0,  # Preserved for backward compatibility
                "fused_score": 0.0,
                "weighted_confidence": 0.0,
                "modality_coverage": 0.0,
                "available_modalities": [],
                "missing_modalities": missing_modalities,
                "failed_modalities": failed_modalities,
                "status": "unavailable",
            }

        total_weight = sum(active_weights)
        fused_score = sum(weighted_levels) / total_weight
        final_level = self.num_to_level(fused_score)

        # The normalized fusion score is a scaled heuristic score, not a clinical probability
        normalized_score = round((fused_score / 3.0) * 100.0, 2)
        weighted_confidence = round(sum(weighted_confidences) / total_weight, 4)
        modality_coverage = round(total_weight, 2)

        return {
            "final_level": final_level,
            "normalized_fusion_score": normalized_score,
            "risk_percentage": normalized_score,  # Preserved for backward compatibility
            "fused_score": round(fused_score, 4),
            "weighted_confidence": weighted_confidence,
            "modality_coverage": modality_coverage,
            "available_modalities": available_modalities,
            "missing_modalities": missing_modalities,
            "failed_modalities": failed_modalities,
            "status": "success",
        }
