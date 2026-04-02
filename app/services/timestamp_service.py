from datetime import datetime, timezone
from zoneinfo import ZoneInfo


def get_current_timestamp() -> str:
    """Return current UTC timestamp in ISO 8601 format with Z suffix."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace('+00:00', 'Z')


def get_local_timestamp(timezone: str = 'Asia/Kolkata') -> str:
    """Convert current UTC time to a local timezone in ISO 8601 format."""
    try:
        tz = ZoneInfo(timezone)
    except Exception:
        tz = ZoneInfo('Asia/Kolkata')
    return datetime.now(tz).replace(microsecond=0).isoformat()


def calculate_latency(start_time: float, end_time: float) -> int:
    """Return latency in milliseconds between two epoch times."""
    latency = int((end_time - start_time) * 1000)
    return latency if latency >= 0 else 0


def attach_timestamp_to_message(message: dict) -> dict:
    """Add created_at and updated_at ISO timestamps to a message payload."""
    if not isinstance(message, dict):
        return message

    timestamp = get_current_timestamp()
    message.setdefault('created_at', timestamp)
    message['updated_at'] = timestamp
    return message
