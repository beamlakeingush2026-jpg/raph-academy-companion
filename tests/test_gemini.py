import base64

import httpx
import pytest

from rag.gemini import GeminiAPIError, GeminiClient


def test_generate_image_posts_prompt_and_decodes_image(monkeypatch):
    expected_image = b"sample png bytes"
    captured = {}
    client = GeminiClient(api_key="test-key", image_model="test-image-model")

    def fake_post(url, payload, extra_headers=None, timeout=None):
        captured["url"] = url
        captured["payload"] = payload
        captured["headers"] = extra_headers
        captured["timeout"] = timeout
        return httpx.Response(
            200,
            json={
                "output_image": {
                    "data": base64.b64encode(expected_image).decode("ascii"),
                    "mime_type": "image/png",
                }
            },
        )

    monkeypatch.setattr(client, "_post", fake_post)
    image, mime_type = client.generate_image("A green leaf on white.")

    assert image == expected_image
    assert mime_type == "image/png"
    assert captured["url"].endswith("/v1beta/interactions")
    assert captured["payload"] == {
        "model": "test-image-model",
        "input": [{"type": "text", "text": "A green leaf on white."}],
    }
    assert captured["headers"] == {"Api-Revision": "2026-05-20"}
    assert captured["timeout"] >= 120


def test_embed_many_posts_batch_and_preserves_embedding_order(monkeypatch):
    captured = {}
    client = GeminiClient(api_key="test-key", embedding_model="test-embedding-model")

    def fake_post(url, payload, extra_headers=None, timeout=None):
        captured["url"] = url
        captured["payload"] = payload
        return httpx.Response(
            200,
            json={
                "embeddings": [
                    {"values": [1.0, 0.0]},
                    {"values": [0.0, 1.0]},
                ]
            },
        )

    monkeypatch.setattr(client, "_post", fake_post)
    vectors = client.embed_many(
        ["first chunk", "second chunk"],
        task_type="RETRIEVAL_DOCUMENT",
    )

    assert vectors == [[1.0, 0.0], [0.0, 1.0]]
    assert captured["url"].endswith(":batchEmbedContents")
    assert captured["payload"] == {
        "requests": [
            {
                "model": "models/test-embedding-model",
                "content": {"parts": [{"text": "first chunk"}]},
                "taskType": "RETRIEVAL_DOCUMENT",
                "outputDimensionality": 768,
            },
            {
                "model": "models/test-embedding-model",
                "content": {"parts": [{"text": "second chunk"}]},
                "taskType": "RETRIEVAL_DOCUMENT",
                "outputDimensionality": 768,
            },
        ]
    }


def test_generate_image_rejects_empty_prompt():
    client = GeminiClient(api_key="test-key")

    with pytest.raises(ValueError, match="Describe the picture"):
        client.generate_image("  ")


def test_generate_image_reports_missing_image():
    client = GeminiClient(api_key="test-key")
    response = httpx.Response(200, json={"outputs": []})
    client._post = lambda *args, **kwargs: response

    with pytest.raises(GeminiAPIError, match="did not return an image"):
        client.generate_image("A green leaf")
