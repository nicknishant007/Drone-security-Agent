
class VLMSampler:
    """
    Selects frames for periodic VLM captioning.

    Sampling is based on video time, not wall-clock time.
    Create one sampler per video-processing session.
    """

    def __init__(
        self,
        interval_seconds: float = 30.0,
        min_gap_seconds: float = 10.0,
    ) -> None:

        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")

        if min_gap_seconds < 0:
            raise ValueError("min_gap_seconds cannot be negative")

        self.interval_ms = interval_seconds * 1000
        self.min_gap_ms = min_gap_seconds * 1000

        self.last_sample_ms: int | None = None

    def should_sample(
        self,
        video_offset_ms: int,
        event_triggered: bool = False,
    ) -> bool:
        """
        Return True if the frame should be sent to the VLM.

        event_triggered can request an earlier caption,
        but never bypasses the minimum gap.
        """

        if video_offset_ms < 0:
            raise ValueError("Video offset cannot be negative")

        if self.last_sample_ms is None:
            self.last_sample_ms = video_offset_ms
            return True

        elapsed = video_offset_ms - self.last_sample_ms

        if elapsed < 0:
            raise ValueError(
                "Frames must arrive in timestamp order"
            )

        if elapsed < self.min_gap_ms:
            return False

        if event_triggered or elapsed >= self.interval_ms:
            self.last_sample_ms = video_offset_ms
            return True

        return False
