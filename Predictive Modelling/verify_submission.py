"""Check the exported model and the evidence used in the report (no retraining)."""
from pathlib import Path
import json
import unittest
import joblib
import numpy as np
import pandas as pd
from churn_ann import validate_raw, probabilities, metrics, feature_frame, RAW, NUM

HERE = Path(__file__).resolve().parent


class SubmissionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = HERE / "results"
        cls.raw = validate_raw(pd.read_csv(HERE / "data" / "team_customer_data.csv"), True)
        cls.clean = cls.raw.drop_duplicates().reset_index(drop=True)
        cls.split = pd.read_csv(cls.out / "split_manifest.csv", dtype={"profile_hash": str})
        cls.bundle = joblib.load(cls.out / "trained_ann.joblib")
        cls.summary = json.loads((cls.out / "results_summary.json").read_text())
        cls.pred = pd.read_csv(cls.out / "test_customer_predictions.csv")

    def test_profile_separation(self):
        groups = [set(g.profile_hash) for _, g in self.split.groupby("partition")]
        for i in range(3):
            for j in range(i):
                self.assertFalse(groups[i] & groups[j])

    def test_split_rows_are_exhaustive(self):
        self.assertEqual(len(self.split), len(self.clean))
        self.assertEqual(self.split.clean_row_id.nunique(), len(self.clean))
        self.assertEqual(set(self.split.clean_row_id), set(range(len(self.clean))))

    def test_scaler_fitted_on_fit_partition_only(self):
        ids = self.split.loc[self.split.partition.eq("fit"), "clean_row_id"]
        expected = feature_frame(self.clean.iloc[ids])[NUM].mean().to_numpy()
        scaler = self.bundle["preprocessor"].named_transformers_["numeric"].named_steps["scale"]
        if hasattr(scaler, "mean_"):
            np.testing.assert_allclose(scaler.mean_, expected, rtol=0, atol=1e-9)
        else:
            mins = feature_frame(self.clean.iloc[ids])[NUM].min().to_numpy()
            np.testing.assert_allclose(scaler.data_min_, mins, rtol=0, atol=1e-9)

    def test_saved_model_reproduces_exported_predictions(self):
        p = probabilities(self.bundle, self.pred[RAW])
        np.testing.assert_allclose(p, self.pred.churn_probability, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(p >= self.bundle["cutoff"], self.pred.predicted_churn)

    def test_report_metrics_match_prediction_rows(self):
        actual = metrics(self.pred.actual_churn.to_numpy(), self.pred.churn_probability.to_numpy(), self.bundle["cutoff"])
        for name, value in actual.items():
            self.assertAlmostEqual(value, self.summary["test_selected"][name], places=10)

    def test_confusion_matrix_counts(self):
        m = self.summary["test_selected"]
        self.assertEqual(m["tn"] + m["fp"] + m["fn"] + m["tp"], len(self.pred))
        self.assertEqual(m["tp"] + m["fn"], int(self.pred.actual_churn.sum()))

    def test_no_outcome_or_cluster_used_as_input(self):
        names = self.bundle["input_features"]
        self.assertEqual(len(names), 21)
        self.assertFalse(any("churn" in s.lower() or "cluster" in s.lower() or "segment" in s.lower() for s in names))

    def test_selection_uses_validation_results(self):
        c = pd.read_csv(self.out / "candidate_comparison.csv")
        best = c.loc[c.validation_log_loss.idxmin()]
        self.assertEqual(best.scaling, self.bundle["config"]["scaling"])
        self.assertEqual(json.loads(best.layers), self.bundle["config"]["layers"])
        sweep = pd.read_csv(self.out / "validation_thresholds.csv")
        pick = sweep.sort_values(["f1", "precision", "cutoff"], ascending=False).iloc[0]
        self.assertAlmostEqual(pick.cutoff, self.bundle["cutoff"], places=10)

    def test_risk_and_cluster_tables_reconcile(self):
        for filename in ["risk_tier_profile.csv", "cluster_test_profile.csv"]:
            d = pd.read_csv(self.out / filename)
            self.assertEqual(int(d.customers.sum()), len(self.pred))
            self.assertEqual(int(d.churners.sum()), int(self.pred.actual_churn.sum()))

    def test_invalid_target_is_rejected(self):
        d = self.raw.head(10).copy(); d.loc[d.index[0], "Churn"] = 8
        with self.assertRaisesRegex(ValueError, "target"):
            validate_raw(d, require_target=True)

    def test_missing_column_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing required"):
            validate_raw(self.raw.drop(columns="tenure"))

    def test_column_order_is_not_significant(self):
        d = self.pred[RAW].head(12)
        np.testing.assert_allclose(probabilities(self.bundle, d), probabilities(self.bundle, d[d.columns[::-1]]), atol=1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
