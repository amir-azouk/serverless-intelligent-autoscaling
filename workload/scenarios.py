
SUPPORTED_SCENARIOS = (
    "constant",
    "spike",
    "gradual_growth",
    "bursty",
    "sudden_drop",
)


def get_request_rate(
    scenario: str,
    elapsed_seconds: float,
    duration_seconds: int,
    base_rate: int,
    peak_rate: int,
) -> int:

    if scenario not in SUPPORTED_SCENARIOS:
        raise ValueError(f"Unsupported scenario: {scenario}")

    if duration_seconds <= 0:
        raise ValueError("Duration must be greater than zero.")

    if base_rate < 0 or peak_rate < base_rate:
        raise ValueError("Rates must satisfy 0 <= base_rate <= peak_rate.")

    progress = min(max(elapsed_seconds / duration_seconds, 0), 1)

    if scenario == "constant":
        return base_rate

    if scenario == "spike":
        spike_start = duration_seconds * 0.4
        spike_end = duration_seconds * 0.6

        if spike_start <= elapsed_seconds < spike_end:
            return peak_rate

        return base_rate

    if scenario == "gradual_growth":
        return round(
            base_rate + (peak_rate - base_rate) * progress
        )

    if scenario == "bursty":
        phase = int(elapsed_seconds) % 10

        if phase >= 5:
            return peak_rate

        return base_rate

    if scenario == "sudden_drop":
        if elapsed_seconds < duration_seconds * 0.5:
            return peak_rate

        return base_rate

    raise ValueError(f"Unsupported scenario: {scenario}")
