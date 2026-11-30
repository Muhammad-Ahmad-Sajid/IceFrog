"""Novelty 2: speed a job keeps when it shares a GPU, learned from our measurements.
kept = 0.997 - 0.043 * (own utilisation) - 0.528 * (partner's utilisation), utilisation as a fraction."""
def predicted_kept(my_util, other_util):
    """my_util, other_util: GPU utilisation in percent, measured with the job running alone."""
    return min(max(0.997 - 0.043 * my_util / 100 - 0.528 * other_util / 100, 0.1), 1.0)
