"""Native function calling via a local llama-server."""

from time import perf_counter
from urllib.parse import urlsplit


class LlamaClient:
    def __init__(self, base_url, model, timeout_s, max_tokens):
        import requests

        url = urlsplit(base_url)
        if (
            url.scheme != "http"
            or url.hostname not in {"127.0.0.1", "::1", "localhost"}
            or url.username is not None
            or url.password is not None
            or url.path not in {"", "/"}
            or url.query
            or url.fragment
        ):
            raise ValueError("llama-server 주소는 로컬 HTTP 루프백이어야 합니다.")
        self.requests = requests
        self.url = base_url.rstrip("/") + "/v1/chat/completions"
        self.model = model
        self.timeout = timeout_s
        self.max_tokens = max_tokens
        self.session = requests.Session()
        self.session.trust_env = False

    def complete(self, messages, tools):
        started = perf_counter()
        try:
            response = self.session.post(
                self.url,
                json={
                    "model": self.model,
                    "messages": messages,
                    "tools": tools,
                    "tool_choice": "auto",
                    "parallel_tool_calls": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "temperature": 0,
                    "max_tokens": self.max_tokens,
                },
                timeout=(4, self.timeout),
                allow_redirects=False,
            )
            if not response.ok or response.is_redirect:
                raise RuntimeError(f"llama-server HTTP {response.status_code}: {response.text[:350]}")
            payload = response.json()
            choice = payload["choices"][0]
        except (self.requests.RequestException, ValueError, KeyError, IndexError) as error:
            raise RuntimeError(f"llama-server 응답 오류: {error}") from error
        if choice.get("finish_reason") == "length":
            raise RuntimeError("LLM 출력이 max_tokens 한도에서 잘렸습니다.")
        metrics = payload.get("timings") or {}
        usage = payload.get("usage") or {}
        return choice["message"], {
            "request_ms": round((perf_counter() - started) * 1000, 2),
            "completion_tokens": usage.get("completion_tokens"),
            "generation_tokens_per_s": metrics.get("predicted_per_second"),
        }

    def close(self):
        self.session.close()
