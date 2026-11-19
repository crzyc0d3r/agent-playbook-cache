import io
import json
import urllib.error
import urllib.request
import urllib.response
from email.message import Message

import pytest

from playbookcache.llm import ANSWER_PROMPT, OpenAIChatLLM, _NoRedirect


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-never-sent")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("OPENAI_MODEL", "mock-model")
    return OpenAIChatLLM()


def response_for(content):
    return io.BytesIO(json.dumps({"choices": [{"message": {"content": content}}]}).encode())


def test_plan_and_answer_http_contracts_use_the_saved_template(model, monkeypatch):
    requests = []
    plan = {"steps": [{"tool": "get_refund_status", "args": {"order_id": "1001"}}],
            "reply_template": "Current {get_refund_status.refund_status}."}
    replies = iter([json.dumps(plan), "Current refunded."])

    def open_mock(req, timeout):
        requests.append((req, timeout))
        return response_for(next(replies))

    monkeypatch.setattr(model._opener, "open", open_mock)
    assert model.plan("refund for order 1001", ["get_refund_status"], "1001") == plan
    result = model.answer("refund for order 1001", {"get_refund_status": {"refund_status": "refunded"}},
                          plan["reply_template"])
    assert result == "Current refunded."
    assert model.stats.calls == 2 and model.stats.kinds == ["plan", "answer"]
    for req, timeout in requests:
        assert req.full_url == "https://example.invalid/v1/chat/completions" and timeout == 60
        assert req.get_header("Authorization") == "Bearer test-key-never-sent"
        assert json.loads(req.data)["model"] == "mock-model"
    assert plan["reply_template"] in json.loads(requests[1][0].data)["messages"][0]["content"]


@pytest.mark.parametrize("plan", [
    {}, {"steps": "bad", "reply_template": "x"},
    {"steps": [{}], "reply_template": "x"},
    {"steps": [{"tool": "not_allowed", "args": {"order_id": "1001"}}], "reply_template": "x"},
    {"steps": [{"tool": "lookup_order", "args": None}], "reply_template": "x"},
    {"steps": [{"tool": "lookup_order", "args": {"order_id": "2001"}}], "reply_template": "x"},
    {"steps": [{"tool": "lookup_order", "args": {"order_id": "1001", "extra": True}}], "reply_template": "x"},
    {"steps": [], "reply_template": ""},
])
def test_invalid_plans_fail_explicitly_before_tools_are_used(model, monkeypatch, plan):
    monkeypatch.setattr(model, "_chat", lambda *_: json.dumps(plan))
    with pytest.raises(ValueError, match="model plan|tool"):
        model.plan("refund for order 1001", ["lookup_order", "get_refund_status"], "1001")


def test_non_json_plan_does_not_silently_use_simulated_results(model, monkeypatch):
    monkeypatch.setattr(model, "_chat", lambda *_: "not JSON")
    with pytest.raises(ValueError, match="JSON plan"):
        model.plan("refund for order 1001", ["lookup_order"], "1001")


@pytest.mark.parametrize("raw", [b"not JSON", b"{}", b'{"choices":[]}',
                                     b'{"choices":[{"message":{"content":null}}]}'])
def test_invalid_response_shapes_fail_clearly(model, monkeypatch, raw):
    monkeypatch.setattr(model._opener, "open", lambda *_args, **_kw: io.BytesIO(raw))
    with pytest.raises(ValueError, match="model response"):
        model._chat("test", "answer")
    assert model.stats.calls == 1


def test_response_size_is_bounded(model, monkeypatch):
    monkeypatch.setattr(model._opener, "open", lambda *_args, **_kw: io.BytesIO(b"x" * 1_048_577))
    with pytest.raises(ValueError, match="exceeds 1 MiB"):
        model._chat("test", "answer")


def test_http_error_never_exposes_response_body_or_credential(model, monkeypatch):
    def fail(*_args, **_kw):
        raise urllib.error.HTTPError("https://example.invalid", 401, "test-key-never-sent", {},
                                     io.BytesIO(b"test-key-never-sent"))

    monkeypatch.setattr(model._opener, "open", fail)
    with pytest.raises(RuntimeError) as result:
        model._chat("test", "answer")
    assert str(result.value) == "model request failed (HTTP 401)"
    assert model.stats.calls == 1


def test_network_error_uses_a_credential_free_message(model, monkeypatch):
    def fail(*_args, **_kw):
        raise urllib.error.URLError("test-key-never-sent")

    monkeypatch.setattr(model._opener, "open", fail)
    with pytest.raises(RuntimeError, match="endpoint could not be reached") as result:
        model._chat("test", "answer")
    assert "test-key" not in str(result.value)


@pytest.mark.parametrize("url", ["http://example.com/v1", "ftp://example.com", "https://u:p@example.com",
                                     "https://example.com?key=secret", "https://example.com#fragment"])
def test_unsafe_base_urls_are_rejected(monkeypatch, url):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-never-sent")
    monkeypatch.setenv("OPENAI_BASE_URL", url)
    with pytest.raises(ValueError, match="OPENAI_BASE_URL"):
        OpenAIChatLLM()


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_redirects_do_not_forward_authorization(model, monkeypatch, status):
    class RedirectTransport(urllib.request.HTTPSHandler):
        def __init__(self):
            super().__init__()
            self.requests = []

        def https_open(self, req):
            self.requests.append(req)
            headers = Message()
            headers["Location"] = "https://other.invalid/collect"
            response = urllib.response.addinfourl(io.BytesIO(b""), headers, req.full_url, status)
            response.msg = "Redirect"
            return response

    transport = RedirectTransport()
    model._opener = urllib.request.build_opener(_NoRedirect(), transport)
    with pytest.raises(RuntimeError, match=f"HTTP {status}"):
        model._chat("test", "answer")
    assert len(transport.requests) == 1
    assert transport.requests[0].full_url == "https://example.invalid/v1/chat/completions"
