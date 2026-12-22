from unittest.mock import Mock

import pytest


@pytest.fixture
def store():
    from app.cache.dynamodb import DynamoDBCache

    client = Mock()
    client.get_item.return_value = {}
    return client, DynamoDBCache(client, "answers", clock=lambda: 100)


def test_dynamodb_round_trip(store, chat_result):
    client, cache = store
    _, answer = chat_result
    assert cache.get("key") is None
    cache.put("key", answer, expires_at=1000)
    write = client.put_item.call_args.kwargs
    assert write["TableName"] == "answers"
    item = write["Item"]
    assert item["cache_key"] == {"S": "key"}
    assert item["expires_at"] == {"N": "1000"}
    assert "private-id" not in str(item) and "req-1" not in str(item)
    client.get_item.return_value = {"Item": item}
    restored = cache.get("key")
    assert restored.text == answer.text
    assert restored.model == answer.model
    assert restored.usage.total_tokens == 10
    assert client.get_item.call_args.kwargs["Key"] == {"cache_key": {"S": "key"}}
    item["expires_at"] = {"N": "100"}
    assert cache.get("key") is None


def test_skip_expired_partial_and_oversized_writes(store, chat_result):
    client, cache = store
    _, answer = chat_result
    cache.put("key", answer, expires_at=100)
    cache.put(
        "key", answer.model_copy(update={"finish_reason": "length"}), expires_at=200
    )
    cache.put("key", answer.model_copy(update={"text": "界" * 140000}), expires_at=200)
    client.put_item.assert_not_called()
