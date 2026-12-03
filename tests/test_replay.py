import unittest
from pathlib import Path
import numpy as np
from ph_yields.data import load_archive
from ph_yields.kalman import replay
from ph_yields.evaluation import dm

class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw, config, _ = load_archive(Path("data"), "test")
        cls.rows = raw.query("horizon_m == 3 and tenor == '10Y'").sort_values("date").reset_index(drop=True)
        cls.config = config.loc[3]

    def test_calendar_and_parity(self):
        rows = self.rows
        self.assertTrue(((rows.target_date - rows.date).dt.days == 91).all())
        out = replay(rows, self.config)
        np.testing.assert_allclose(out.Kalman, rows.y_pred_kalman, rtol=0, atol=1e-10)
        np.testing.assert_allclose(out.updated_weight, rows.w_xgb, rtol=0, atol=1e-10)

    def test_target_cannot_change_forecast_through_maturity(self):
        changed = self.rows.copy()
        changed.loc[20,"y_true"] += 50
        first = replay(self.rows, self.config)
        second = replay(changed, self.config)
        maturity = changed.loc[20,"target_date"]
        np.testing.assert_array_equal(first.loc[:maturity,"Kalman"],second.loc[:maturity,"Kalman"])
        self.assertTrue((abs(first.Kalman-second.Kalman)>1e-9).any())

    def test_dm_symmetry(self):
        d = np.array([1.,-2.,1.,3.,1.,-1.])
        a,p = dm(d,1)
        b,q = dm(-d,1)
        self.assertAlmostEqual(a,-b)
        self.assertEqual(p,q)
