import time
from typing import TypedDict

from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from src.base import BaseQAPipeline, Prediction
from src.prompts import (
    build_agent_decision_messages,
    build_rag_messages,
)
from src.retrieval import HybridRetriever
from src.web_search import CachedWebSearch


class GroundedAnswer(BaseModel):
    answer: str = Field(
        description=(
            "The shortest complete factual answer supported strictly by the "
            "provided context passages or web snippets, or exactly UNANSWERABLE "
            "when the evidence does not contain the answer."
        )
    )


class AgentState(TypedDict):
    question: str
    messages: list
    local_docs: list[dict]
    web_docs: list[dict]
    retrieved_ids: list[str]
    web_calls: int
    llm_calls: int
    steps: int
    input_tokens: int
    output_tokens: int
    trajectory: list[dict]
    final_answer: str


class AgenticRAGPipeline(BaseQAPipeline):
    def __init__(
        self,
        retriever: HybridRetriever,
        web_searcher: CachedWebSearch,
        model_name: str = "qwen2.5:7b",
        mode: str = "few_shot",
        top_k: int = 3,
        max_steps: int = 2,
        synth_variant: str = "v2_extractive",
        decision_variant: str = "v1_default",
    ):
        if mode not in ("zero_shot", "few_shot"):
            raise ValueError("mode must be 'zero_shot' or 'few_shot'")

        super().__init__(
            name=(
                f"p4_agentic_rag_{mode}_{synth_variant}_{model_name}"
            )
        )

        self.retriever = retriever
        self.web_searcher = web_searcher
        self.model_name = model_name
        self.mode = mode
        self.top_k = top_k
        self.max_steps = max_steps
        self.synth_variant = synth_variant
        self.decision_variant = decision_variant
        self.last_trajectory: list[dict] = []
        self.last_llm_calls: int = 0

        self.tools = self._build_tools()
        self.tool_map = {t.name: t for t in self.tools}

        decision_llm = ChatOllama(
            model=model_name,
            temperature=0,
            num_predict=128,
            client_kwargs={"timeout": 20.0},
        )
        self.agent_llm = decision_llm.bind_tools(self.tools)

        synth_llm = ChatOllama(
            model=model_name,
            temperature=0,
            num_predict=64,
            client_kwargs={"timeout": 20.0},
        )
        self.structured_llm = synth_llm.with_structured_output(
            GroundedAnswer,
            include_raw=True,
        )

        self.graph = self._compile_graph()

    def _build_tools(self) -> list:
        retriever = self.retriever
        web_searcher = self.web_searcher
        top_k = self.top_k

        @tool(
            "refine_local_search",
            description=(
                "Search the local document corpus again with rewritten keywords "
                "when initial local passages miss the target entity or fact."
            ),
        )
        def refine_local_search(query: str) -> str:
            docs = retriever.retrieve(query, top_k=top_k)
            if not docs:
                return "No local passages found."
            return "\n\n".join(
                f"[Local {d['id']}] {d['text']}" for d in docs
            )

        @tool(
            "web_search",
            description=(
                "Search the external web for factual evidence when the local "
                "corpus does not contain information needed to answer the question."
            ),
        )
        def web_search(query: str) -> str:
            hits = web_searcher.search(query)
            if not hits:
                return "No relevant web results found."
            return "\n\n".join(
                f"[Web: {h['title']}] {h['snippet']}" for h in hits
            )

        return [refine_local_search, web_search]

    @staticmethod
    def _extract_usage(raw_msg) -> tuple[int, int]:
        if raw_msg is None:
            return 0, 0
        usage = getattr(raw_msg, "usage_metadata", None)
        if not usage:
            return 0, 0
        return (
            int(usage.get("input_tokens", 0)),
            int(usage.get("output_tokens", 0)),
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

    def _node_local_retrieve(self, state: AgentState) -> dict:
        docs = self.retriever.retrieve(state["question"], top_k=self.top_k)
        ids = [d["id"] for d in docs]
        messages = build_agent_decision_messages(
            question=state["question"],
            local_docs=docs,
            mode=self.mode,
            variant=self.decision_variant,
        )
        traj = list(state["trajectory"])
        traj.append({"node": "local_retrieve", "retrieved_ids": ids})
        return {
            "local_docs": docs,
            "retrieved_ids": ids,
            "messages": messages,
            "trajectory": traj,
        }

    def _node_agent_reason(self, state: AgentState) -> dict:
        traj = list(state["trajectory"])
        try:
            response = self.agent_llm.invoke(state["messages"])
            in_tok, out_tok = self._extract_usage(response)
            tool_calls = getattr(response, "tool_calls", None) or []
            traj.append(
                {
                    "node": "agent_reason",
                    "step": state["steps"],
                    "tool_calls": [
                        {"name": tc["name"], "args": tc["args"]}
                        for tc in tool_calls
                    ],
                }
            )
            return {
                "messages": state["messages"] + [response],
                "llm_calls": state["llm_calls"] + 1,
                "input_tokens": state["input_tokens"] + in_tok,
                "output_tokens": state["output_tokens"] + out_tok,
                "trajectory": traj,
            }
        except Exception as e:
            traj.append({"node": "agent_reason_error", "error": str(e)})
            return {
                "steps": self.max_steps,
                "trajectory": traj,
            }

    def _route_after_agent(self, state: AgentState) -> str:
        if state["steps"] >= self.max_steps:
            return "synthesize"
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", None)
        if tool_calls:
            return "tools"
        return "synthesize"

    def _node_execute_tools(self, state: AgentState) -> dict:
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", None) or []

        new_messages = list(state["messages"])
        local_docs = list(state["local_docs"])
        web_docs = list(state["web_docs"])
        retrieved_ids = list(state["retrieved_ids"])
        web_calls = state["web_calls"]
        traj = list(state["trajectory"])

        for call in tool_calls:
            t_name = call.get("name", "")
            t_args = call.get("args", {})
            t_id = call.get("id", "call_0")
            query_arg = str(t_args.get("query", state["question"]))

            if t_name == "refine_local_search":
                extra_docs = self.retriever.retrieve(query_arg, top_k=self.top_k)
                existing_ids = set(retrieved_ids)
                for d in extra_docs:
                    if d["id"] not in existing_ids:
                        local_docs.append(d)
                        retrieved_ids.append(d["id"])
                        existing_ids.add(d["id"])
                obs = (
                    "\n\n".join(f"[Local {d['id']}] {d['text']}" for d in extra_docs)
                    if extra_docs
                    else "No local passages found."
                )
            elif t_name == "web_search":
                hits = self.web_searcher.search(query_arg)
                web_calls += 1
                for idx, h in enumerate(hits, start=len(web_docs) + 1):
                    web_docs.append(
                        {
                            "id": f"web_{idx}",
                            "text": f"{h['title']}: {h['snippet']}".strip(": "),
                        }
                    )
                obs = (
                    "\n\n".join(
                        f"[Web: {h['title']}] {h['snippet']}" for h in hits
                    )
                    if hits
                    else "No relevant web results found."
                )
            else:
                obs = f"Unknown tool: {t_name}"

            traj.append(
                {
                    "node": "tool",
                    "name": t_name,
                    "args": t_args,
                }
            )
            new_messages.append(
                ToolMessage(content=obs, tool_call_id=t_id)
            )

        return {
            "messages": new_messages,
            "local_docs": local_docs,
            "web_docs": web_docs,
            "retrieved_ids": retrieved_ids,
            "web_calls": web_calls,
            "steps": state["steps"] + 1,
            "trajectory": traj,
        }

    def _node_synthesize_answer(self, state: AgentState) -> dict:
        combined_docs = list(state["local_docs"]) + list(state["web_docs"])
        synth_messages = build_rag_messages(
            question=state["question"],
            docs=combined_docs,
            mode=self.mode,
            variant=self.synth_variant,
        )

        traj = list(state["trajectory"])
        try:
            response = self.structured_llm.invoke(synth_messages)
            parsed = response.get("parsed")
            raw_msg = response.get("raw")
            in_tok, out_tok = self._extract_usage(raw_msg)
            answer_text = self._extract_answer(parsed)
        except Exception as e:
            in_tok, out_tok = 0, 0
            answer_text = "UNANSWERABLE"
            traj.append({"node": "synthesize_error", "error": str(e)})

        traj.append({"node": "synthesize_answer", "answer": answer_text})

        return {
            "final_answer": answer_text,
            "llm_calls": state["llm_calls"] + 1,
            "input_tokens": state["input_tokens"] + in_tok,
            "output_tokens": state["output_tokens"] + out_tok,
            "trajectory": traj,
        }

    def _compile_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("local_retrieve", self._node_local_retrieve)
        graph.add_node("agent_reason", self._node_agent_reason)
        graph.add_node("execute_tools", self._node_execute_tools)
        graph.add_node("synthesize_answer", self._node_synthesize_answer)

        graph.add_edge(START, "local_retrieve")
        graph.add_edge("local_retrieve", "agent_reason")
        graph.add_conditional_edges(
            "agent_reason",
            self._route_after_agent,
            {
                "tools": "execute_tools",
                "synthesize": "synthesize_answer",
            },
        )
        graph.add_edge("execute_tools", "agent_reason")
        graph.add_edge("synthesize_answer", END)

        return graph.compile()

    def predict(self, question: str) -> Prediction:
        start_time = time.perf_counter()

        initial_state: AgentState = {
            "question": question,
            "messages": [],
            "local_docs": [],
            "web_docs": [],
            "retrieved_ids": [],
            "web_calls": 0,
            "llm_calls": 0,
            "steps": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "trajectory": [],
            "final_answer": "UNANSWERABLE",
        }

        try:
            final_state = self.graph.invoke(initial_state)
            elapsed = time.perf_counter() - start_time
        except Exception as e:
            elapsed = time.perf_counter() - start_time
            print(f"\nError en {self.name}: {e}")
            final_state = initial_state

        self.last_trajectory = final_state["trajectory"]
        self.last_llm_calls = final_state["llm_calls"]

        return Prediction(
            question=question,
            prediction=final_state["final_answer"],
            retrieved_ids=final_state["retrieved_ids"],
            latency_s=elapsed,
            input_tokens=final_state["input_tokens"],
            output_tokens=final_state["output_tokens"],
            web_calls=final_state["web_calls"],
        )