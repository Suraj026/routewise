import json
from collections.abc import Callable
from time import time

from botocore.client import BaseClient

from app.schemas import Generation


class DynamoDBCache:
    def __init__(
        self, client: BaseClient, table: str, *, clock: Callable[[], float] = time
    ):
        self.client = client
        self.table = table
        self.clock = clock

    def get(self, key: str) -> Generation | None:
        result = self.client.get_item(
            TableName=self.table, Key={"cache_key": {"S": key}}, ConsistentRead=True
        )
        item = result.get("Item")
        if not item or int(item["expires_at"]["N"]) <= self.clock():
            return None
        data = json.loads(item["answer"]["S"])
        answer = Generation(request_id="cached", latency_ms=0, **data)
        return answer if answer.finish_reason == "stop" else None

    def put(self, key: str, value: Generation, expires_at: float) -> None:
        expiry = int(expires_at)
        if value.finish_reason != "stop" or expiry <= self.clock():
            return
        payload = value.model_dump_json(
            include={"model", "text", "finish_reason", "usage"}, round_trip=True
        )
        if len(payload.encode()) >= 390 * 1024:
            return
        self.client.put_item(
            TableName=self.table,
            Item={
                "cache_key": {"S": key},
                "expires_at": {"N": str(expiry)},
                "answer": {"S": payload},
            },
        )
