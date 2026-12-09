from math import sqrt

def steps(slopes_seen, step_size):
    result = []

    for slopes in slopes_seen:
        if not slopes:
            result.append(0.0)
            continue

        mean = sum(slopes) / len(slopes)

        variance = sum(
            (s - mean) ** 2 for s in slopes
        ) / len(slopes)

        rms = sqrt(mean ** 2 + variance)

        if rms == 0:
            result.append(0.0)
        else:
            result.append(
                -step_size * mean / rms
            )

    return result