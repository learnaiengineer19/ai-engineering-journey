
import unittest

from mcp_lessons.insurance_capstone import (
    required_evidence,
    verify_evidence,
)


def record(tool, data, is_error=False):
    return {
        "tool": tool,
        "data": data,
        "is_error": is_error,
    }


class TestInsuranceCapstone(unittest.TestCase):

    def test_claim_question_requirements(self):
        required = required_evidence(
            "What is the status and amount of CLM1004?"
        )

        self.assertEqual(
            required,
            {"secure__get_claim_details"},
        )

    def test_combined_question_requirements(self):
        required = required_evidence(
            "What is the claim status, audit status "
            "and total approved exposure of CLM1004?"
        )

        self.assertEqual(
            required,
            {
                "secure__get_claim_details",
                "reports__get_claim_details",
                "secure__calculate_approved_exposure",
            },
        )

    def test_complete_evidence(self):
        question = (
            "What is the claim status, audit status "
            "and total approved exposure of CLM1004?"
        )

        evidence = {
            "secure__get_claim_details": record(
                "secure__get_claim_details",
                {
                    "found": True,
                    "claim_id": "CLM1004",
                    "status": "Approved",
                    "amount": 3200.0,
                },
            ),
            "reports__get_claim_details": record(
                "reports__get_claim_details",
                {
                    "found": True,
                    "claim_id": "CLM1004",
                    "audit_status": "Reviewed",
                    "review_required": False,
                },
            ),
            "secure__calculate_approved_exposure": record(
                "secure__calculate_approved_exposure",
                {
                    "claim_count": 2,
                    "total_amount": 4050.0,
                },
            ),
        }

        report = verify_evidence(question, evidence)

        self.assertTrue(report["complete"])
        self.assertEqual(report["missing"], [])

    def test_missing_audit_evidence(self):
        question = (
            "What is the claim status and "
            "audit status of CLM1004?"
        )

        evidence = {
            "secure__get_claim_details": record(
                "secure__get_claim_details",
                {
                    "found": True,
                    "status": "Approved",
                    "amount": 3200.0,
                },
            ),
        }

        report = verify_evidence(question, evidence)

        self.assertFalse(report["complete"])
        self.assertTrue(
            any(
                "reports__get_claim_details" in item
                for item in report["missing"]
            )
        )

    def test_permission_error_is_not_success(self):
        question = (
            "What is the total approved exposure?"
        )

        evidence = {
            "secure__calculate_approved_exposure": record(
                "secure__calculate_approved_exposure",
                {
                    "error": "Permission denied",
                },
                is_error=True,
            ),
        }

        report = verify_evidence(question, evidence)

        self.assertFalse(report["complete"])

    def test_unknown_question_is_not_verified(self):
        report = verify_evidence(
            "Explain insurance to me",
            {},
        )

        self.assertFalse(report["complete"])


if __name__ == "__main__":
    unittest.main()
