"""Automated rejection of invalid chronological evaluation proposals."""

from __future__ import annotations

from datetime import date

from customer_intelligence.m0.targeted_review import (
    candidate_h180_protocol,
    previous_invalid_proposal_should_fail,
    validate_temporal_protocol,
)


def test_previous_invalid_section_6_2_pattern_is_rejected():
    result = previous_invalid_proposal_should_fail()
    assert result["expected_to_fail"] is True
    assert result["rejected_as_intended"] is True
    assert result["passed"] is False
    assert result["checks"]["no_validation_test_overlap"] is False
    assert result["checks"]["validation_labels_available_before_selection"] is False


def test_candidate_h180_protocol_passes_core_checks():
    proto = candidate_h180_protocol(observation_end=date(2017, 3, 31))
    result = validate_temporal_protocol(proto)
    assert result["passed"] is True
    assert result["checks"]["no_train_validation_overlap"] is True
    assert result["checks"]["no_validation_test_overlap"] is True
    assert result["checks"]["train_labels_available_at_initial_fit"] is True
    assert result["checks"]["validation_labels_available_before_selection"] is True
    assert result["checks"]["complete_test_payment_followup"] is True
    assert result["checks"]["all_test_L30_predictions_on_or_after_final_fit_selection"] is True
    assert result["details"]["validation_label_ready"] == "2016-06-28"
    assert result["details"]["test_label_ready"] == "2017-03-29"
    # Payment maturity does not imply full churn ascertainment through H+grace.
    assert result["details"]["full_H_plus_grace_churn_ascertainment_for_all_test"] is False
