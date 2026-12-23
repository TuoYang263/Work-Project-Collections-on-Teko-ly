"""One infrastructure wake window; never triggers a DAG."""
from datetime import timedelta, timezone

UTC = timezone.utc


def window(now, wake_minute, max_minutes):
    if (now.tzinfo is None or type(wake_minute) is not int
            or not 0 <= wake_minute < 360 or type(max_minutes) is not int
            or not 360 - wake_minute + 5 <= max_minutes <= 720):
        raise ValueError("Reviewed pre-06:00 UTC wake and bounded deadline required")
    utc = now.astimezone(UTC)
    midnight = utc.replace(hour=0, minute=0, second=0, microsecond=0)
    wake = midnight + timedelta(minutes=wake_minute)
    if utc < wake:
        wake -= timedelta(days=1)
    end = wake.replace(hour=6, minute=0, second=0, microsecond=0)
    return wake, end, wake + timedelta(minutes=max_minutes)
