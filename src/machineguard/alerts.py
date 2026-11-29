"""Turn a stream of per-window verdicts into a steady status, so one noisy window does not raise an alarm.

The numbers are demonstration defaults, not an industry standard: a plant sets them from how many false
alarms it tolerates against how long it can wait to notice a real fault.
"""

from collections import deque

HEALTHY, WATCH, ALERT = 0, 1, 2
LEVEL_NAMES = {HEALTHY: "Healthy", WATCH: "Watch", ALERT: "Alert"}


class AlertTracker:
    """The alert rule applied one reading at a time, for a live stream. alert_levels() runs it over a whole list.

    - ALERT once `alert_at` of the last `window` readings are faults.
    - It stays ALERT until `clear_after` readings in a row are Normal.
    - WATCH while at least one of the last `window` readings is a fault and the status is not ALERT.
    - HEALTHY otherwise.
    """

    def __init__(self, window=5, alert_at=3, clear_after=10):
        if not 1 <= alert_at <= window:
            raise ValueError("alert_at must be between 1 and window")
        if clear_after < window:
            raise ValueError(
                "clear_after must be at least window, or the status would clear while faults are still in view"
            )
        self._alert_at = alert_at
        self._clear_after = clear_after
        self._recent = deque(maxlen=window)
        self._normal_streak = 0
        self._in_alert = False

    def update(self, fault):
        """Take the next reading (True if the model called it a fault) and return the new status."""
        self._recent.append(bool(fault))
        self._normal_streak = 0 if fault else self._normal_streak + 1
        faults_in_view = sum(self._recent)
        if self._in_alert and self._normal_streak >= self._clear_after:
            self._in_alert = False
        if not self._in_alert and faults_in_view >= self._alert_at:
            self._in_alert = True
        return ALERT if self._in_alert else WATCH if faults_in_view else HEALTHY

    @property
    def faults_in_view(self):
        return sum(self._recent)


def alert_levels(is_fault, window=5, alert_at=3, clear_after=10):
    """The status after each reading of a recorded sequence (see AlertTracker for the rule)."""
    tracker = AlertTracker(window, alert_at, clear_after)
    return [tracker.update(fault) for fault in is_fault]
