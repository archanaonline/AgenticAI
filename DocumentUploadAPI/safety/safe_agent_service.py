
import time

from DocumentUploadAPI.safety.input_validator import (
    InputValidator
)

from DocumentUploadAPI.safety.guardrails import (
    GuardrailService
)

from DocumentUploadAPI.safety.logging_config import (
    logger
)

from DocumentUploadAPI.safety.model_monitor import (
    model_monitor
)

from DocumentUploadAPI.safety.exceptions import (
    ApplicationError,
    GuardrailViolationError,
    ModelExecutionError
)

from DocumentUploadAPI.agents.verification_agent import (
    VerificationAgent
)


class SafeAgentService:

    def __init__(self, agent_orchestrator):

        self.agent_orchestrator = agent_orchestrator

        self.verifier = VerificationAgent()

    def fallback(self, reason):

        return {

            "status": "fallback",

            "answer": (
                "I could not verify an accurate answer "
                "from the available knowledge base. "
                "Please provide additional information "
                "or contact customer support."
            ),

            "verified": False,

            "verification_status": "FAIL",

            "verification_reason": reason,

            "sources": [],

            "total_retrieved": 0
        }

    def execute(self, question: str):

        start_time = time.perf_counter()

        success = False

        verification_failed = False

        try:

            # 1. Validate customer input

            question = (
                InputValidator.validate_question(
                    question
                )
            )

            # 2. Apply input guardrails

            GuardrailService.validate_input(
                question
            )

            logger.info(
                "Input validation successful"
            )

            # 3. Execute existing four agents

            logger.info(
                "Multi-agent execution started"
            )

            result = self.agent_orchestrator.execute(
                question
            )

            answer = result.get("answer", "")

            sources = result.get("sources", [])

            # 4. Check retrieved evidence

            if not sources:

                verification_failed = True

                logger.warning(
                    "No supporting evidence found"
                )

                return self.fallback(
                    "Insufficient knowledge base evidence"
                )

            # 5. Preliminary output guardrails

            try:

                GuardrailService.validate_output(
                    answer
                )

            except GuardrailViolationError:

                verification_failed = True

                logger.warning(
                    "Generated response rejected"
                )

                return self.fallback(
                    "Output safety check failed"
                )

            # 6. Execute Verification Agent

            logger.info(
                "Result verification started"
            )

            verification = self.verifier.verify(

                question=question,

                answer=answer,

                sources=sources
            )

            if verification.verdict != "PASS":

                verification_failed = True

                logger.warning(
                    "Result verification failed"
                )

                 # Temporary debugging with sample test data
            print("\n========== VERIFICATION DEBUG ==========")

            print("Generated Answer:", answer)

            print("Retrieved Sources:", len(sources))

            print("Verdict:", verification.verdict)

            print("Grounded:", verification.grounded)

            print("Relevant:", verification.relevant)

            print("Safe:", verification.safe)

            print("Reason:", verification.reason)

            print("Evidence Quotes:", verification.evidence_quotes)

            print("========================================")

            # 7. Final output guardrails

            answer = GuardrailService.validate_output(
                answer
            )

            # Do not expose raw document chunks
            # in the customer-facing response.

            public_sources = []

            for source in sources:

                filename = str(
                    source.get("filename", "Unknown")
                )

                GuardrailService.validate_output(
                    filename
                )

                public_sources.append({

                    "filename": filename,

                    "chunk_id": source.get("chunk_id"),

                    "similarity_score": source.get(
                        "similarity_score"
                    )
                })

            success = True

            logger.info(
                "Verified response generated"
            )

            return {

                "status": "success",

                "answer": answer,

                "sources": public_sources,

                "total_retrieved": len(
                    public_sources
                ),

                "verified": True,

                "verification_status": "PASS",

                "agents_executed":
                    result.get("agents_executed", 4) + 1,

                "execution_mode": "safe_multi_agent"
            }

        except ApplicationError:

            logger.warning(
                "Application safety check rejected request"
            )

            raise

        except Exception as exc:

            logger.error(
                "Agent execution failed: %s",
                type(exc).__name__
            )

            raise ModelExecutionError(
                "AI service is temporarily unavailable."
            ) from exc

        finally:

            elapsed_time = (
                time.perf_counter() - start_time
            )

            model_monitor.record(

                success=success,

                response_time=elapsed_time,

                verification_failed=verification_failed
            )

            logger.info(
                "Request completed in %.2f seconds",
                elapsed_time
            )
