import time
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama

from src.base import BaseQAPipeline, Prediction
from src.prompts import build_no_rag_messages

#Controlar la salida del LLM en base a una reglas (description) (pydantic)
class ShortAnswer(BaseModel):
    answer: str = Field(
        description=(
            "The shortest complete factual answer supported by the model's "
            "knowledge, or exactly UNANSWERABLE when the question cannot "
            "be answered reliably."
        )
    )


class NoRAGPipeline(BaseQAPipeline):

    def __init__(
        self,
        model_name: str = "qwen2.5:7b",
        mode: str = "few_shot",
        prompt_variant: str = "v1_default",
    ):
        if mode not in ("zero_shot", "few_shot"):
            raise ValueError(
                "mode must be 'zero_shot' or 'few_shot'"
            )

        super().__init__(
            name=f"p1_no_rag_{mode}_{model_name}"
        )

        self.mode = mode
        self.model_name = model_name
        self.prompt_variant = prompt_variant

        # Identical model configuration for both conditions.
        llm = ChatOllama(
            model=model_name,
            temperature=0,
            num_predict=64,
            client_kwargs={"timeout": 15.0},
        )

        self.structured_llm = llm.with_structured_output(
            ShortAnswer,
            include_raw=True
        )

    @staticmethod
    def _extract_answer(parsed) -> str:
        """Safely extract and validate the structured answer."""

        if parsed is None:
            return "UNANSWERABLE"

        if isinstance(parsed, dict):
            answer = parsed.get("answer")
        else:
            answer = getattr(parsed, "answer", None)

        if answer is None:
            return "UNANSWERABLE"

        answer = str(answer).strip()

        if not answer:
            return "UNANSWERABLE"

        if answer.upper().strip(" .") == "UNANSWERABLE":
            return "UNANSWERABLE"

        return answer

    def predict(self, question: str) -> Prediction:

        messages = build_no_rag_messages(
            question=question,
            mode=self.mode,
            variant=self.prompt_variant,
        )

        start_time = time.perf_counter()

        input_tokens = 0
        output_tokens = 0

        try:
            response = self.structured_llm.invoke(messages)

            elapsed = time.perf_counter() - start_time

            parsed = response.get("parsed")
            raw_msg = response.get("raw")

            answer_text = self._extract_answer(parsed)

            # Extract token usage when available.
            if raw_msg is not None:
                usage = getattr(
                    raw_msg,
                    "usage_metadata",
                    None
                )

                if usage:
                    input_tokens = usage.get(
                        "input_tokens", 0
                    )

                    output_tokens = usage.get(
                        "output_tokens", 0
                    )

        except Exception:
            elapsed = time.perf_counter() - start_time
            answer_text = "UNANSWERABLE"

        return Prediction(
            question=question,
            prediction=answer_text,
            retrieved_ids=[],
            latency_s=elapsed,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            web_calls=0,
        )