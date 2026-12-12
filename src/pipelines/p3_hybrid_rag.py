import time
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama

from src.base import BaseQAPipeline, Prediction
from src.prompts import build_rag_messages
from src.retrieval import HybridRetriever


class GroundedAnswer(BaseModel):
    answer: str = Field(
        description=(
            "The shortest complete factual answer supported strictly by the "
            "provided context passages, or exactly UNANSWERABLE when the "
            "passages do not contain the answer."
        )
    )


class HybridRAGPipeline(BaseQAPipeline):
    def __init__(
        self,
        retriever: HybridRetriever,
        model_name: str = "qwen2.5:7b",
        mode: str = "few_shot",
        top_k: int = 3,
        prompt_variant: str = "v1_default",
    ):
        if mode not in ("zero_shot", "few_shot"):
            raise ValueError("mode must be 'zero_shot' or 'few_shot'")

        super().__init__(
            name=(
                f"p3_hybrid_rag_{retriever.fusion_method}_"
                f"{mode}_{prompt_variant}_{model_name}"
            )
        )

        self.retriever = retriever
        self.model_name = model_name
        self.mode = mode
        self.top_k = top_k
        self.prompt_variant = prompt_variant

        llm = ChatOllama(
            model=model_name,
            temperature=0,
            num_predict=64,
            client_kwargs={"timeout": 20.0},
        )

        self.structured_llm = llm.with_structured_output(
            GroundedAnswer,
            include_raw=True,
        )

    @staticmethod
    def _extract_answer(parsed) -> str:
        if parsed is None:
            return "UNANSWERABLE"

        if isinstance(parsed, dict):
            answer = parsed.get("answer")
        else:
            answer = getattr(parsed, "answer", None)

        if answer is None:
            return "UNANSWERABLE"

        answer = str(answer).strip()

        if not answer or answer.upper().strip(" .") == "UNANSWERABLE":
            return "UNANSWERABLE"

        return answer

    def predict(self, question: str) -> Prediction:
        start_time = time.perf_counter()

        docs = self.retriever.retrieve(question, top_k=self.top_k)
        retrieved_ids = [doc["id"] for doc in docs]

        messages = build_rag_messages(
            question=question,
            docs=docs,
            mode=self.mode,
            variant=self.prompt_variant,
        )

        input_tokens = 0
        output_tokens = 0

        try:
            response = self.structured_llm.invoke(messages)
            elapsed = time.perf_counter() - start_time

            parsed = response.get("parsed")
            raw_msg = response.get("raw")

            answer_text = self._extract_answer(parsed)

            if raw_msg is not None:
                usage = getattr(raw_msg, "usage_metadata", None)
                if usage:
                    input_tokens = usage.get("input_tokens", 0)
                    output_tokens = usage.get("output_tokens", 0)

        except Exception as e:
            elapsed = time.perf_counter() - start_time
            print(f"\nError en {self.name}: {e}")
            answer_text = "UNANSWERABLE"

        return Prediction(
            question=question,
            prediction=answer_text,
            retrieved_ids=retrieved_ids,
            latency_s=elapsed,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            web_calls=0,
        )