"""Checks on paper estimates and the monthly order convention."""
import tempfile
import unittest
from pathlib import Path

from scripts import reproduce as study


class AccountingTests(unittest.TestCase):
    def test_month_boundary_uses_order_date(self):
        def opening(day, value):
            return dict(valuation_open=day, **dict.fromkeys(study.METHODS, value))

        nav = [
            opening("2025-01-30", 1),
            opening("2025-01-31", 1.2),
            opening("2025-02-03", 1.1),
            opening("2025-02-04", 0.99),
        ]
        returns = study.order_months(nav)
        self.assertAlmostEqual(returns["2025-01"]["original"], 10)
        self.assertAlmostEqual(returns["2025-02"]["original"], -10)

    def test_ties_stay_in_win_denominator(self):
        months = {}
        for i, gain in enumerate([0.5, 0.0, -0.1, 1e-10]):
            months[i] = dict.fromkeys(study.METHODS, 1)
            months[i]["single_gate"] += gain
        single = next(study.paired({"demo": months}))
        self.assertEqual(single["months_ahead"], 1)
        self.assertEqual(single["win_pct"], 25)

    def test_duplicate_session_rejected(self):
        daily = [{"order_date": "2025-01-02"}] * 2
        with self.assertRaisesRegex(ValueError, "calendar"):
            study.check_dates(
                daily, "order_date", "2025-01-02", "2025-01-02", 2, "demo"
            )


class PaperResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = study.reproduce()

    def test_full_table(self):
        full = self.tables["full_period"]
        self.assertEqual(len(full), 7)
        self.assertEqual(
            [round(full[-1][k], 2) for k in study.METHODS],
            [18.79, 30.91, 45.30, 25.53, 24.59, 24.38],
        )
        self.assertTrue(all(r["multiscale_gate"] > r["original"] for r in full[:-1]))

    def test_order_month_results(self):
        self.assertEqual(len(self.tables["monthly_returns"]), 7 * 46)
        pairs = {
            (r["method"], r["baseline"]): r
            for r in self.tables["paired"]
            if r["market"] == "mean"
        }
        multi = pairs["multiscale_gate", "original"]
        self.assertAlmostEqual(multi["mean_pp"], 0.261988687, places=9)
        self.assertEqual(multi["months_ahead"], 31)
        self.assertAlmostEqual(multi["win_pct"], 100 * 31 / 46)
        self.assertEqual(
            round(pairs["multiscale_gate", "single_gate"]["mean_pp"], 3), 0.169
        )

    def test_sensitivity(self):
        samples = {r["omitted"]: r for r in self.tables["sensitivity"]}
        self.assertEqual(samples["2026-04"]["months"], 45)
        self.assertEqual(
            round(samples["2026-04"]["multiscale_minus_original_pp"], 3), 0.210
        )
        self.assertEqual(samples["2023"]["months"], 34)
        self.assertEqual(
            round(samples["csi300"]["multiscale_minus_original_pp"], 3), 0.205
        )

    def test_archives_remain_distinct(self):
        gaps = self.tables["archive_difference"]
        self.assertEqual(len(gaps), 36)
        biggest = max(gaps, key=lambda r: abs(r["difference_pp"]))
        self.assertEqual(
            (biggest["market"], biggest["method"]), ("nasdaq100", "tail_fold")
        )
        self.assertEqual(round(biggest["difference_pp"], 4), -2.2785)

    def test_rank_and_overlap(self):
        fields = self.tables["strength_summary"]
        gate = next(
            r
            for r in fields
            if r["method"] == "multiscale_gate" and r["strength"] == 0.5
        )
        self.assertEqual(round(gate["mean_spearman"], 4), 0.9761)
        self.assertEqual(round(gate["target_overlap_pct"], 2), 84.10)
        self.assertEqual(round(gate["held_overlap_pct"], 2), 51.42)

    def test_reference_mismatch_rejected(self):
        full = [r.copy() for r in self.tables["full_period"]]
        full[0]["original"] += 1
        with self.assertRaisesRegex(ValueError, "Full-period table mismatch"):
            study.verify(study.DATA, dict(self.tables, full_period=full))

    def test_export_and_source_protection(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            study.export(self.tables, out)
            for name, rows in self.tables.items():
                self.assertEqual(len(study.read_csv(out / f"{name}.csv")), len(rows))
        with self.assertRaisesRegex(ValueError, "outside results"):
            study.export(self.tables, study.DATA / "paper46")


if __name__ == "__main__":
    unittest.main()
