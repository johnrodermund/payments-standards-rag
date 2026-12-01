"""Bedrock's bedrock-mantle endpoint: OpenAI's Responses API, authenticated with a short-term Bedrock API key
made from the AWS credentials in use (a task role in Lambda). No real AWS or network calls here."""

import json

import httpx
import openai
import pytest

from payments_rag.llm.backends import (
    BedrockMantleBackend,
    LLMUnavailableError,
    OpenAIBackend,
    make_backend,
)
from payments_rag.llm.budget import price_for
from payments_rag.llm.generation import SYSTEM_PROMPT, build_prompt
from tests.test_ask import HITS
from tests.test_openai_backend import ok, response_body


def mantle_with(handler, tokens=None, region="us-east-2"):
    seen = []
    tokens = iter(tokens or ["bedrock-api-key-one", "bedrock-api-key-two", "bedrock-api-key-three"])

    def record(request):
        seen.append(request)
        return handler(request)

    client = openai.OpenAI(
        api_key="placeholder",
        base_url=f"https://bedrock-mantle.{region}.api.aws/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(record)),
    )
    return BedrockMantleBackend(client=client, token_provider=lambda: next(tokens), region=region), seen


def test_request_goes_to_the_regional_mantle_endpoint_with_the_same_responses_shape():
    backend, seen = mantle_with(ok(response_body()))
    system, messages = build_prompt("What is the creditor agent?", HITS)
    backend.send(backend.build_request(system, messages, 700))
    assert seen[0].url.host == "bedrock-mantle.us-east-2.api.aws"
    assert seen[0].url.path == "/v1/responses"
    sent = json.loads(seen[0].content)
    assert sent["model"] == "openai.gpt-oss-120b"
    assert sent["max_output_tokens"] == 700 and sent["reasoning"] == {"effort": "low"} and sent["store"] is False


def test_the_system_prompt_travels_as_a_developer_message_because_mantle_drops_instructions():
    # Checked live 2026-12-01: bedrock-mantle ignores the Responses API `instructions` field without an error,
    # so the citation and passages-are-data rules were silently lost. A developer message is honoured.
    backend, _ = mantle_with(ok(response_body()))
    system, messages = build_prompt("What is the creditor agent?", HITS)
    request = backend.build_request(system, messages, 700)
    assert "instructions" not in request
    assert request["input"] == [{"role": "developer", "content": SYSTEM_PROMPT}, *messages]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Optional (0..1)【1】.", "Optional (0..1)[1]."),
        ("Urgent or High【2】【3】", "Urgent or High[2][3]"),
        ("See【1†L3-L5】", "See[1]"),
        ("Already bracketed [1].", "Already bracketed [1]."),
        ("No citation at all.", "No citation at all."),
    ],
)
def test_gpt_oss_lenticular_citations_become_the_bracket_form_the_citation_check_reads(raw, expected):
    # gpt-oss writes 【1】 (its trained style) even when told to write [1]; the numbers are still checked downstream.
    backend, _ = mantle_with(ok(response_body(text=raw)))
    assert backend.send(backend.build_request("s", [{"role": "user", "content": "q"}], 700)).text == expected


def test_each_call_signs_with_a_fresh_short_term_key_not_the_placeholder():
    backend, seen = mantle_with(ok(response_body()))
    request = backend.build_request("s", [{"role": "user", "content": "q"}], 700)
    backend.send(request)
    backend.send(request)
    assert seen[0].headers["authorization"] == "Bearer bedrock-api-key-one"
    assert seen[1].headers["authorization"] == "Bearer bedrock-api-key-two"


def test_the_key_is_not_part_of_the_request_so_cache_keys_stay_stable():
    backend, _ = mantle_with(ok(response_body()))
    request = backend.build_request("s", [{"role": "user", "content": "q"}], 700)
    assert "bedrock-api-key" not in json.dumps(request)


def test_access_errors_become_llm_unavailable_and_never_carry_the_key():
    body = {"error": {"message": "openai.gpt-6-luna is not available for this account.", "type": "permission_error"}}
    backend, _ = mantle_with(ok(body, status=401))
    with pytest.raises(LLMUnavailableError, match="Bedrock Mantle") as exc:
        backend.send(backend.build_request("s", [{"role": "user", "content": "q"}], 700))
    assert "bedrock-api-key" not in str(exc.value)


def test_missing_aws_credentials_become_llm_unavailable():
    def no_credentials():
        raise RuntimeError("No AWS credentials found.")

    client = openai.OpenAI(api_key="placeholder", base_url="https://bedrock-mantle.us-east-2.api.aws/v1", max_retries=0)
    backend = BedrockMantleBackend(client=client, token_provider=no_credentials, region="us-east-2")
    with pytest.raises(LLMUnavailableError, match="credentials"):
        backend.send(backend.build_request("s", [{"role": "user", "content": "q"}], 700))


def test_model_and_region_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("BEDROCK_MANTLE_MODEL", "openai.gpt-oss-20b")
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    backend = BedrockMantleBackend(token_provider=lambda: "k")
    assert backend.model == "openai.gpt-oss-20b"
    assert str(backend.client.base_url) == "https://bedrock-mantle.us-west-2.api.aws/v1/"


def test_a_region_is_required(monkeypatch):
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
    with pytest.raises(ValueError, match="AWS_REGION"):
        BedrockMantleBackend(token_provider=lambda: "k")


def test_llm_provider_bedrock_mantle_selects_the_backend(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "bedrock-mantle")
    backend = make_backend(client=object(), token_provider=lambda: "k", region="us-east-2")
    assert isinstance(backend, BedrockMantleBackend) and backend.name == "bedrock-mantle"


def test_mantle_and_openai_requests_never_share_a_cache_key():
    system, messages = build_prompt("q", HITS)
    m = BedrockMantleBackend(client=object(), token_provider=lambda: "k", region="us-east-2").build_request(system, messages, 700)
    o = OpenAIBackend(client=object()).build_request(system, messages, 700)
    assert m != o


def test_gpt_oss_120b_has_a_recorded_price():
    assert price_for("openai.gpt-oss-120b") != (5.0, 25.0)  # not the deliberately high fallback
