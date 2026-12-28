"""The agent loop: LLM decides, tools execute, results are explained.

One chat turn works like this:

1. Send the system prompt, the conversation history and the new user message
   to Ollama, together with the tool specification.
2. If the LLM answers with text, that is the reply (general questions).
3. If the LLM requests a tool, run it. ``predict_iris_species`` grounds the
   arguments in the user's text, validates them with Role 1's schema and
   calls the real ``/predict`` API.
4. On success, the tool result goes back to the LLM, which explains it. The
   explanation is checked against the real prediction and replaced by a
   deterministic template if it does not match.
5. If measurements are missing or invalid, or the prediction service fails,
   the agent replies with a deterministic message and never a prediction.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from agent import metrics, tracing
from agent.config import AgentSettings, ToolMode
from agent.conversation import Conversation, ConversationStore, Turn
from agent.errors import (
    AgentError,
    ErrorCode,
    LLMError,
    LLMThinkingNotSupportedError,
    LLMToolsNotSupportedError,
    PredictionServiceError,
)
from agent.llm import OllamaClient, ToolCall
from agent.observability import current_request_id
from agent.prompts import prediction_explanation
from agent.schemas import ChatResponse, ErrorInfo, PredictionResult, ToolCallRecord, ToolCallStatus
from agent.services.prediction_client import PredictionClient
from agent.tool_calling import JsonToolStrategy, ToolCallingStrategy, resolve_strategy
from agent.tools import PredictIrisSpeciesTool, ToolContext, ToolOutcome, ToolRegistry

logger = logging.getLogger(__name__)

# Tool outcomes after which the agent answers deterministically instead of asking the LLM again.
_STOP_STATUSES = {ToolCallStatus.NEEDS_INPUT, ToolCallStatus.INVALID_INPUT, ToolCallStatus.SERVICE_ERROR}

ROUND_LIMIT_MESSAGE = (
    "I could not complete this request, so no prediction was made. "
    "Please rephrase it, and include all four measurements if you want a prediction."
)

# HTTP status for each error code returned by POST /agent/chat. Codes not listed
# here are handled answers (HTTP 200) with the error described in the body.
HTTP_STATUS_FOR_ERROR: dict[str, int] = {
    ErrorCode.LLM_UNAVAILABLE.value: 503,
    ErrorCode.LLM_MODEL_NOT_FOUND.value: 503,
    ErrorCode.LLM_TIMEOUT.value: 504,
    ErrorCode.LLM_INVALID_RESPONSE.value: 502,
    ErrorCode.INTERNAL_ERROR.value: 500,
}


class IrisAgent:
    """Natural-language assistant that uses ``/predict`` as a tool."""

    def __init__(
        self,
        settings: AgentSettings,
        llm: OllamaClient,
        registry: ToolRegistry,
        store: ConversationStore,
        *,
        prediction_client: PredictionClient | None = None,
        strategy: ToolCallingStrategy | None = None,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.registry = registry
        self.store = store
        self.prediction_client = prediction_client
        self._strategy = strategy
        self._strategy_lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings: AgentSettings) -> IrisAgent:
        """Wire the real Ollama and prediction clients from configuration."""
        llm = OllamaClient(settings)
        prediction_client = PredictionClient(
            settings.prediction_api_url,
            timeout=settings.prediction_timeout,
            connect_timeout=settings.connect_timeout,
        )
        registry = ToolRegistry([PredictIrisSpeciesTool(prediction_client)])
        store = ConversationStore(
            max_conversations=settings.max_conversations,
            ttl_seconds=settings.conversation_ttl,
            max_turns=settings.max_history_turns,
        )
        return cls(settings, llm, registry, store, prediction_client=prediction_client)

    def close(self) -> None:
        self.llm.close()
        if self.prediction_client is not None:
            self.prediction_client.close()

    @property
    def tool_mode(self) -> str | None:
        return self._strategy.mode if self._strategy else None

    # ------------------------------------------------------------------ chat

    def chat(self, message: str, conversation_id: str | None = None) -> ChatResponse:
        """Answer one user message. Never raises for LLM or prediction-service failures.

        Role 4: the turn is the root span of one MLflow trace, tagged with the
        request_id that also appears in every log line, and is counted in the
        SLO metrics (``agent_chat_turns_total``).
        """
        started = time.perf_counter()
        conversation = self.store.get_or_create(conversation_id)
        with tracing.span("chat_turn", tracing.AGENT, inputs={"message": message}) as root:
            tracing.TRACER.tag_trace({"request_id": current_request_id(), "conversation_id": conversation.id,
                                      "llm_model": self.settings.ollama_model})
            try:
                response = self._run_turn(conversation, message)
            except AgentError as exc:
                log = logger.warning if isinstance(exc, LLMError) else logger.error
                log("chat_failed code=%s detail=%s", exc.code.value, exc)
                response = self._response(conversation.id, exc.user_message, [], None,
                                          error=ErrorInfo(code=exc.code.value, message=exc.user_message))
            elapsed = time.perf_counter() - started
            error_code = response.error.code if response.error else None
            outcome = metrics.record_chat_turn(error_code, elapsed)
            root.set_outputs({"response": response.response,
                              "prediction": response.prediction.class_name if response.prediction else None})
            root.set_attributes({"outcome": outcome, "error_code": error_code, "tool_called": response.tool_called,
                                 "tool_mode": response.tool_mode, "duration_ms": round(elapsed * 1000)})
            if outcome == "failed":
                root.set_error(error_code or "failed")
            tracing.TRACER.tag_trace({"outcome": outcome, "error_code": error_code})
        logger.info(
            "chat_turn conversation=%s tool_calls=%s api_called=%s prediction=%s error=%s duration_ms=%d",
            conversation.id, [r.name for r in response.tool_calls],
            any(r.api_called for r in response.tool_calls),
            response.prediction.class_name if response.prediction else None,
            error_code, elapsed * 1000,
        )
        return response

    def _run_turn(self, conversation: Conversation, message: str) -> ChatResponse:
        turn = Turn(user_message=message, messages=[{"role": "user", "content": message}])
        user_texts = [*conversation.user_texts(), message]
        records: list[ToolCallRecord] = []
        prediction: PredictionResult | None = None
        strategy = self._get_strategy()
        # Retrieval step: the earlier turns of this conversation are the context given to the LLM.
        with tracing.span("retrieve_conversation_history", tracing.RETRIEVER,
                          inputs={"conversation_id": conversation.id}) as retrieval:
            history = conversation.history()
            retrieval.set_outputs({"messages": history})
            retrieval.set_attributes({"messages_retrieved": len(history),
                                      "turns_retrieved": len(conversation.user_texts())})

        rounds = 0
        while rounds < self.settings.max_tool_rounds:
            messages = [
                {"role": "system", "content": strategy.system_prompt(self.registry)},
                *history,
                *turn.messages,
            ]
            try:
                reply = strategy.complete(self.llm, messages, self.registry)
            except LLMToolsNotSupportedError:
                if self.settings.tool_mode is not ToolMode.AUTO or strategy.mode == JsonToolStrategy.mode:
                    raise
                strategy = self._switch_to_json(strategy)
                continue
            except LLMThinkingNotSupportedError:
                if strategy.think is None:
                    raise
                logger.warning("think_option_rejected model=%s; retrying without it", self.settings.ollama_model)
                strategy.think = None
                continue
            except LLMError:
                if prediction is None:
                    raise
                # The real prediction exists; explain it without the LLM rather than fail.
                logger.warning("llm_failed_after_prediction; using template explanation")
                return self._finish(conversation, turn, strategy, prediction_explanation(prediction),
                                    records, prediction)
            rounds += 1

            if not reply.tool_calls:
                return self._finish(conversation, turn, strategy, self._final_text(reply.content, prediction),
                                    records, prediction)

            turn.messages.append(strategy.assistant_message(reply))
            for call in reply.tool_calls:
                outcome = self._execute(call, user_texts)
                records.append(_record(call, outcome))
                turn.messages.append(strategy.tool_result_message(call, outcome.payload))
                if outcome.status is ToolCallStatus.SUCCESS:
                    prediction = outcome.prediction
                elif outcome.status in _STOP_STATUSES:
                    text = outcome.user_message or ROUND_LIMIT_MESSAGE
                    error = ErrorInfo(code=outcome.error_code or ErrorCode.INTERNAL_ERROR.value, message=text)
                    return self._finish(conversation, turn, strategy, text, records, prediction,
                                        error=error, missing=outcome.missing_fields)

        if prediction is not None:
            return self._finish(conversation, turn, strategy, prediction_explanation(prediction),
                                records, prediction)
        logger.warning("tool_round_limit_reached rounds=%d", rounds)
        return self._finish(conversation, turn, strategy, ROUND_LIMIT_MESSAGE, records, None,
                            error=ErrorInfo(code=ErrorCode.TOOL_ROUND_LIMIT.value, message=ROUND_LIMIT_MESSAGE))

    # --------------------------------------------------------------- helpers

    def _get_strategy(self) -> ToolCallingStrategy:
        with self._strategy_lock:
            if self._strategy is None:
                self._strategy = resolve_strategy(self.settings, self.llm)
            return self._strategy

    def _switch_to_json(self, current: ToolCallingStrategy) -> ToolCallingStrategy:
        logger.warning("native_tools_not_supported model=%s; switching to JSON fallback", self.settings.ollama_model)
        with self._strategy_lock:
            self._strategy = JsonToolStrategy(current.think)
            return self._strategy

    def _execute(self, call: ToolCall, user_texts: list[str]) -> ToolOutcome:
        """Run one tool call inside a TOOL span and count it (Role 4)."""
        started = time.perf_counter()
        with tracing.span(f"tool.{call.name}", tracing.TOOL, inputs=dict(call.arguments)) as span:
            outcome = self._execute_tool(call, user_texts)
            tool_label = call.name if self.registry.get(call.name) is not None else "unsupported"
            metrics.TOOL_CALLS.labels(tool=tool_label, status=outcome.status.value).inc()
            metrics.TOOL_LATENCY.labels(tool=tool_label).observe(time.perf_counter() - started)
            span.set_outputs(outcome.payload)
            span.set_attributes({"status": outcome.status.value, "api_called": outcome.api_called,
                                 "error_code": outcome.error_code})
            if outcome.status is ToolCallStatus.SUCCESS and outcome.prediction is not None:
                metrics.PREDICTIONS.labels(class_name=outcome.prediction.class_name).inc()
                scores = metrics.DRIFT.observe(outcome.validated_input or outcome.prediction.input)
                span.set_attributes({f"drift_score.{name}": score for name, score in scores.items()})
            elif outcome.status is ToolCallStatus.SERVICE_ERROR:
                span.set_error(outcome.error_code or "service_error")
        return outcome

    def _execute_tool(self, call: ToolCall, user_texts: list[str]) -> ToolOutcome:
        if call.parse_error:
            return ToolOutcome(
                status=ToolCallStatus.INVALID_ARGUMENTS,
                payload={"status": "error", "error_code": "invalid_arguments",
                         "message": f"Tool arguments must be a JSON object ({call.parse_error}). Try again."},
                error_code="invalid_arguments",
            )
        tool = self.registry.get(call.name)
        if tool is None:
            logger.warning("unsupported_tool_requested name=%r", call.name)
            return ToolOutcome(
                status=ToolCallStatus.UNSUPPORTED_TOOL,
                payload={"status": "error", "error_code": "unsupported_tool",
                         "message": f"There is no tool named {call.name!r}. "
                                    f"Available tools: {', '.join(self.registry.names)}."},
                error_code="unsupported_tool",
            )
        try:
            outcome = tool.run(call.arguments, ToolContext(user_texts=tuple(user_texts)))
        except PredictionServiceError as exc:  # defensive: tools normally convert these
            logger.error("tool_service_error name=%s detail=%s", call.name, exc)
            return ToolOutcome(status=ToolCallStatus.SERVICE_ERROR, payload={"status": "error"},
                               api_called=True, error_code=exc.code.value, user_message=exc.user_message)
        except Exception:
            logger.exception("tool_crashed name=%s", call.name)
            message = "Something went wrong while running the prediction tool. No prediction was made."
            return ToolOutcome(status=ToolCallStatus.SERVICE_ERROR, payload={"status": "error"},
                               error_code=ErrorCode.INTERNAL_ERROR.value, user_message=message)
        logger.info("tool_call name=%s status=%s api_called=%s", call.name, outcome.status.value, outcome.api_called)
        return outcome

    @staticmethod
    def _final_text(content: str, prediction: PredictionResult | None) -> str:
        """Keep the LLM's explanation only if it is consistent with the real prediction."""
        if prediction is None:
            return content
        reason = None
        if prediction.class_name.lower() not in content.lower():
            reason = "class_name_missing"
        elif "%" in content:
            reason = "percentage_not_returned_by_api"
        if reason:
            logger.warning("llm_explanation_replaced reason=%s", reason)
            return prediction_explanation(prediction)
        return content

    def _finish(
        self,
        conversation: Conversation,
        turn: Turn,
        strategy: ToolCallingStrategy,
        text: str,
        records: list[ToolCallRecord],
        prediction: PredictionResult | None,
        *,
        error: ErrorInfo | None = None,
        missing: list[str] | None = None,
    ) -> ChatResponse:
        turn.messages.append(strategy.assistant_text(text))
        self.store.save_turn(conversation, turn)
        return self._response(conversation.id, text, records, prediction, error=error, missing=missing,
                              tool_mode=strategy.mode)

    def _response(
        self,
        conversation_id: str,
        text: str,
        records: list[ToolCallRecord],
        prediction: PredictionResult | None,
        *,
        error: ErrorInfo | None = None,
        missing: list[str] | None = None,
        tool_mode: str | None = None,
    ) -> ChatResponse:
        return ChatResponse(
            conversation_id=conversation_id,
            response=text,
            tool_called=bool(records),
            tool_name=records[-1].name if records else None,
            tool_calls=records,
            prediction=prediction,
            missing_fields=missing or [],
            error=error,
            tool_mode=tool_mode or self.tool_mode,
            llm_model=self.settings.ollama_model,
        )

    # ---------------------------------------------------------------- health

    def dependency_status(self) -> dict[str, Any]:
        """Reachability of Ollama (and the configured model) and of the prediction API."""
        ollama: dict[str, Any] = {"model": self.settings.ollama_model}
        try:
            ollama["status"] = "ok" if self.llm.model_installed() else "model_missing"
        except LLMError as exc:
            ollama["status"] = exc.code.value
        prediction: dict[str, Any] = {}
        if self.prediction_client is None:
            prediction["status"] = "not_configured"
        else:
            try:
                body = self.prediction_client.health()
                healthy = body.get("status") == "healthy" and body.get("model_loaded") is True
                prediction["status"] = "ok" if healthy else "degraded"
            except PredictionServiceError as exc:
                prediction["status"] = exc.code.value
        overall = "ok" if ollama["status"] == "ok" and prediction["status"] == "ok" else "degraded"
        return {"status": overall, "ollama": ollama, "prediction_api": prediction, "tool_mode": self.tool_mode}


def _record(call: ToolCall, outcome: ToolOutcome) -> ToolCallRecord:
    return ToolCallRecord(
        name=call.name,
        arguments=dict(call.arguments),
        status=outcome.status,
        api_called=outcome.api_called,
        validated_input=outcome.validated_input,
        error_code=outcome.error_code,
    )
