"""Fast tests that need no video: timestamps, smoothing, segment building."""
import unittest

from avs.video import Sample, build_segments, format_timestamp, smooth


def make_samples(scores, step=0.5):
    return [Sample(index=i, time=i * step, score=s, box=(0, 0, 10, 10), faces=1 if s else 0)
            for i, s in enumerate(scores)]


class TimestampTests(unittest.TestCase):
    def test_under_a_minute(self):
        self.assertEqual(format_timestamp(3.5), "00:03.500")
        self.assertEqual(format_timestamp(0), "00:00.000")

    def test_minutes(self):
        self.assertEqual(format_timestamp(75.25), "01:15.250")

    def test_hours(self):
        self.assertEqual(format_timestamp(3725.0), "1:02:05.000")

    def test_negative_is_clamped(self):
        self.assertEqual(format_timestamp(-4), "00:00.000")


class SmoothTests(unittest.TestCase):
    def test_fills_a_single_dip(self):
        raw = [0.5, 0.5, 0.2, 0.5, 0.5]
        self.assertEqual(smooth(raw)[2], 0.5)

    def test_keeps_a_run_of_low_scores(self):
        raw = [0.5, 0.1, 0.1, 0.1, 0.5]
        self.assertLess(smooth(raw)[2], 0.2)

    def test_short_input_is_untouched(self):
        self.assertEqual(smooth([0.1, 0.9]), [0.1, 0.9])


class SegmentTests(unittest.TestCase):
    def test_two_runs_become_two_segments(self):
        scores = [0.0] * 4 + [0.6] * 6 + [0.0] * 10 + [0.7] * 6 + [0.0] * 4
        samples = make_samples(scores)
        segments = build_segments(samples, scores, threshold=0.363, step=0.5,
                                  duration=len(scores) * 0.5, gap=2.5, min_duration=0.5)
        self.assertEqual(len(segments), 2)
        self.assertAlmostEqual(segments[0].start, 2.0)
        self.assertAlmostEqual(segments[0].end, 5.0)
        self.assertAlmostEqual(segments[1].start, 10.0)

    def test_short_blip_is_dropped(self):
        scores = [0.0] * 10 + [0.6] + [0.0] * 10
        samples = make_samples(scores, step=0.25)
        segments = build_segments(samples, scores, threshold=0.363, step=0.25,
                                  duration=len(scores) * 0.25, gap=2.5, min_duration=0.5)
        self.assertEqual(segments, [])

    def test_best_score_wins_the_snapshot(self):
        scores = [0.4, 0.55, 0.45]
        samples = make_samples(scores)
        segments = build_segments(samples, scores, threshold=0.363, step=0.5,
                                  duration=1.5, gap=2.5, min_duration=0.1)
        self.assertAlmostEqual(segments[0].best_time, 0.5)
        self.assertAlmostEqual(segments[0].best_score, 0.55)


if __name__ == "__main__":
    unittest.main()
