import unittest
from rei_wam.training import learning_rate, validate_at


class ScheduleTest(unittest.TestCase):
    def test_schedule(self):
        rates = [learning_rate(s) for s in range(1, 100001)]
        self.assertAlmostEqual(rates[0], 6e-6, places=14)
        self.assertAlmostEqual(rates[19999], 1.41e-4, places=14)
        self.assertAlmostEqual(rates[-1], 6e-5, places=14)
        self.assertAlmostEqual(rates[59999], 1.005e-4, places=14)
        self.assertEqual(rates[:20000], sorted(rates[:20000]))
        self.assertEqual(rates[19999:], sorted(rates[19999:], reverse=True))
        self.assertEqual([s for s in range(100001) if validate_at(s)],
                         [50000, 60000, 70000, 80000, 90000, 100000])
