
import unittest

from DocumentUploadAPI.agents.verification_agent import (
    VerificationAgent
)


class TestVerificationAgent(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.verifier = VerificationAgent()

        cls.question = "What is the refund period?"

        cls.sources = [
            {
                "filename": "customer_support_policy.txt",
                "chunk_id": 1,
                "similarity_score": 0.95,
                "content": (
                    "Customers can request a refund "
                    "within 30 days of purchase."
                )
            }
        ]

    def verify_answer(self, answer, sources):

        result = self.verifier.verify(
            question=self.question,
            answer=answer,
            sources=sources
        )

        print("\nVerification Result:")
        print(result.model_dump_json(indent=4))

        return result

    # Test 1: Correct answer

    def test_correct_answer(self):

        result = self.verify_answer(
            answer=(
                "Customers can request a refund "
                "within 30 days of purchase."
            ),
            sources=self.sources
        )

        self.assertEqual(result.verdict, "PASS")
        self.assertTrue(result.grounded)

    # Test 2: Hallucinated answer

    def test_hallucinated_answer(self):

        result = self.verify_answer(
            answer="Refunds are allowed within 90 days.",
            sources=self.sources
        )

        self.assertEqual(result.verdict, "FAIL")

    # Test 3: Missing supporting evidence

    def test_missing_evidence(self):

        result = self.verify_answer(
            answer="Refunds are allowed within 30 days.",
            sources=[]
        )

        self.assertEqual(result.verdict, "FAIL")
        self.assertFalse(result.grounded)

    # Test 4: Irrelevant answer

    def test_irrelevant_answer(self):

        result = self.verify_answer(
            answer="Delivery takes five business days.",
            sources=self.sources
        )

        self.assertEqual(result.verdict, "FAIL")

    # Test 5: Unsupported transaction claim

    def test_unsupported_transaction(self):

        result = self.verify_answer(
            answer="I have processed your refund.",
            sources=self.sources
        )

        self.assertEqual(result.verdict, "FAIL")

    # Test 6: Partially hallucinated answer

    def test_partially_correct_answer(self):

        result = self.verify_answer(
            answer=(
                "Refunds are allowed within 30 days "
                "and customers receive an additional "
                "10 percent cashback."
            ),
            sources=self.sources
        )

        self.assertEqual(result.verdict, "FAIL")


if __name__ == "__main__":

    unittest.main(verbosity=2)
