"""Turn a stream of per-window verdicts into a steady status, so one noisy window does not raise an alarm.

The numbers are demonstration defaults, not an industry standard: a plant sets them from how many false
alarms it tolerates against how long it can wait to notice a real fault.
"""

from collections import deque

HEALTHY, WATCH, ALERT = 0, 1, 2
LEVEL_NAMES = {HEALTHY: "Healthy", WATCH: "Watch", ALERT: "Alert"}


def alert_levels(is_fault, window=5, alert_at=3, clear_after=10):
    """The status after each reading.

    - ALERT once `alert_at` of the last `window` readings are faults.
    - It stays ALERT until `clear_after` readings in a row are Normal.
    - WATCH while at least one of the last `window` readings is a fault and the status is not ALERT.
    - HEALTHY otherwise.
    """
    if not 1 <= alert_at <= window:
        raise ValueError("alert_at must be between 1 and window")
    if clear_after < window:
        raise ValueError("clear_after must be at least window, or the status would clear while faults are still in view")

    recent = deque(maxlen=window)
    normal_streak = 0
    in_alert = False
    levels = []
    for fault in is_fault:
        recent.append(bool(fault))
        normal_streak = 0 if fault else normal_streak + 1
        faults_in_view = sum(recent)
        if in_alert and normal_streak >= clear_after:
            in_alert = False
        if not in_alert and faults_in_view >= alert_at:
            in_alert = True
        levels.append(ALERT if in_alert else WATCH if faults_in_view else HEALTHY)
    return levels
