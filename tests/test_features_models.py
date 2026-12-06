"""Guard shared feature contracts, scratch estimators, and evaluation utilities."""

import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from student_performance.evaluation import (
    analyze_residuals,
    bootstrap_regression_ci,
    evaluate_binary_warning,
    evaluate_regression_baselines,
    validate_student_split_integrity,
)
from student_performance.features import (
    BASE_FEATURES_REG,
    FEATURE_ORDER_CLF,
    FEATURE_ORDER_REG,
    build_classification_features,
    build_regression_features,
    engineer_features_dict,
)
from student_performance.models import LinearRegressionManual, LinearRegressionScratch
from student_performance.paths import DATASET_PATH


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_csv(DATASET_PATH)

    def test_batch_and_single_student_features_agree_without_mutation(self):
        original = self.data.copy(deep=True)
        batch_reg = build_regression_features(self.data)
        batch_clf = build_classification_features(self.data)
        self.assertEqual(list(batch_reg.columns), FEATURE_ORDER_REG)
        self.assertEqual(list(batch_clf.columns), FEATURE_ORDER_CLF)
        for student_id in (8, 98, 99, 491, 595):
            row = self.data[self.data.stud_id == student_id].iloc[0]
            reg, clf = engineer_features_dict(row.to_dict())
            np.testing.assert_array_equal(reg.values[0], batch_reg.loc[row.name].values)
            np.testing.assert_array_equal(clf.values[0], batch_clf.loc[row.name].values)
        pd.testing.assert_frame_equal(self.data, original)

    def test_known_student_derived_values(self):
        row = self.data[self.data.stud_id == 595]
        features = build_regression_features(row).iloc[0]
        expected = {"gpa_trend": -.09, "gpa_avg": 3.305, "gpa2_sq": 10.6276,
                    "gpa1_x_gpa2": 10.921, "study_hours_avg": 24.3,
                    "gpa2_x_drl": 2.8688, "gpa_trend_x_hours": -2.187}
        for name, value in expected.items():
            self.assertAlmostEqual(features[name], value, places=10)

    def test_classification_does_not_require_third_semester_data(self):
        data = self.data.drop(columns=[name for name in self.data if "K3" in name])
        pd.testing.assert_frame_equal(
            build_classification_features(data), build_classification_features(self.data),
        )

    def test_engineered_features_exclude_future_outcomes_and_validate_missing_columns(self):
        forbidden = {
            "gpa3", "cgpa", "Tong_Tin_Chi", "So_Gio_Tu_Hoc_K3",
            "So_Lan_Tham_Gia_HD_K3", "Diem_Ren_Luyen_K3", "status_K3",
            "Xep_Loai_DRL", "Xep_Loai_Hoc_Luc",
        }
        self.assertTrue(forbidden.isdisjoint(FEATURE_ORDER_REG))
        self.assertTrue(forbidden.isdisjoint(FEATURE_ORDER_CLF))
        self.assertNotIn("Tin_Chi_K3", FEATURE_ORDER_CLF)

        with self.assertRaises(ValueError):
            build_regression_features(self.data.drop(columns=["gpa2"]))
        with self.assertRaises(ValueError):
            build_classification_features(self.data.drop(columns=["gpa1"]))
        with self.assertRaises(ValueError):
            engineer_features_dict({"gpa1": 3.0})


class ScratchModelTests(unittest.TestCase):
    def test_gradient_descent_learns_a_known_line(self):
        features = np.array([[-1.], [0.], [1.]])
        targets = np.array([1., 3., 5.])
        model = LinearRegressionScratch().fit(features, targets)
        np.testing.assert_allclose(model.predict(features), targets, atol=1e-10)
        self.assertAlmostEqual(model.bias, 3.)
        self.assertAlmostEqual(model.weights[0], 2.)
        self.assertGreater(model.loss_history[0], model.loss_history[-1])

    def test_gradient_descent_converges_to_sklearn_ols_on_well_conditioned_data(self):
        rng = np.random.default_rng(42)
        X_raw = rng.normal(size=(250, 5))
        true_w = np.array([0.8, -0.4, 0.25, 0.15, -0.3])
        y = 2.5 + X_raw @ true_w + rng.normal(scale=0.1, size=250)
        X_scaled = StandardScaler().fit_transform(X_raw)

        gd = LinearRegressionScratch(learning_rate=0.05, n_iterations=3000).fit(X_scaled, y)
        ols = LinearRegression().fit(X_scaled, y)

        np.testing.assert_allclose(gd.weights, ols.coef_, atol=1e-5)
        self.assertAlmostEqual(gd.bias, float(ols.intercept_), places=5)
        np.testing.assert_allclose(gd.predict(X_scaled), ols.predict(X_scaled), atol=1e-5)
        self.assertAlmostEqual(gd.score(X_scaled, y), float(ols.score(X_scaled, y)), places=6)

    def test_gradient_descent_matches_ols_on_base_project_features(self):
        df = pd.read_csv(DATASET_PATH)
        active = df[df["status_K3"] == "Active"]
        X_base = StandardScaler().fit_transform(active[BASE_FEATURES_REG])
        y = active["gpa3"].to_numpy(dtype=np.float64)

        gd = LinearRegressionScratch(learning_rate=0.1, n_iterations=8000).fit(X_base, y)
        ols = LinearRegression().fit(X_base, y)

        np.testing.assert_allclose(gd.weights, ols.coef_, atol=1e-4)
        self.assertAlmostEqual(gd.bias, float(ols.intercept_), places=4)
        np.testing.assert_allclose(gd.predict(X_base), ols.predict(X_base), atol=1e-4)

    def test_manual_ols_handles_dependent_columns(self):
        features = np.array([[-1., -2.], [0., 0.], [1., 2.]])
        targets = np.array([1., 3., 5.])
        model = LinearRegressionManual(method="normal_equation").fit(features, targets)
        np.testing.assert_allclose(model.predict(features), targets, atol=1e-12)
        self.assertAlmostEqual(model.score(features, targets), 1.)

    def test_refitting_resets_learned_state(self):
        features = np.array([[-1.], [0.], [1.]])
        model = LinearRegressionScratch(n_iterations=50).fit(features, np.array([1., 3., 5.]))
        model.fit(features, np.zeros(3))
        np.testing.assert_array_equal(model.weights, [0.])
        self.assertEqual(model.bias, 0.)
        self.assertEqual(len(model.loss_history), 50)

    def test_scratch_model_input_validation_and_constant_target_score(self):
        with self.assertRaises(ValueError):
            LinearRegressionScratch(learning_rate=0.0)
        with self.assertRaises(ValueError):
            LinearRegressionScratch(n_iterations=0)

        model = LinearRegressionScratch(n_iterations=10)
        with self.assertRaises(RuntimeError):
            model.predict(np.array([[1.0]]))
        with self.assertRaises(ValueError):
            model.fit(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
        with self.assertRaises(ValueError):
            model.fit(np.array([[1.0], [np.nan]]), np.array([1.0, 2.0]))
        with self.assertRaises(ValueError):
            model.fit(np.array([[1.0], [2.0]]), np.array([1.0]))

        model.fit(np.array([[0.0], [1.0]]), np.array([2.0, 2.0]))
        self.assertEqual(model.score(np.array([[0.0], [1.0]]), np.array([2.0, 2.0])), 0.0)
        converged = LinearRegressionScratch(learning_rate=0.5, n_iterations=200).fit(
            np.array([[0.0], [1.0]]), np.array([2.0, 2.0])
        )
        self.assertEqual(converged.score(np.array([[0.0], [1.0]]), np.array([2.0, 2.0])), 1.0)


class EvaluationTests(unittest.TestCase):
    def test_student_split_integrity_checks(self):
        df = pd.read_csv(DATASET_PATH)
        self.assertTrue(validate_student_split_integrity(df))

        duplicated = pd.concat([df.iloc[:1], df.iloc[:1]], ignore_index=True)
        with self.assertRaises(ValueError):
            validate_student_split_integrity(duplicated)
        with self.assertRaises(ValueError):
            validate_student_split_integrity(df.drop(columns=["stud_id"]))

    def test_baselines_confidence_intervals_residuals_and_warning_metrics(self):
        df = pd.read_csv(DATASET_PATH)
        active = df[df["status_K3"] == "Active"]
        X = build_regression_features(active)
        y = active["gpa3"].to_numpy(dtype=np.float64)
        baselines = evaluate_regression_baselines(X.iloc[:600], X.iloc[600:], y[:600], y[600:])
        self.assertEqual(len(baselines), 4)
        self.assertTrue(all("r2" in row and "rmse" in row and "mae" in row for row in baselines))

        ci = bootstrap_regression_ci(y[600:], X.iloc[600:]["gpa2"].to_numpy(), n_boot=100)
        self.assertLessEqual(ci["rmse"][0], ci["rmse"][1])
        self.assertLessEqual(ci["mae"][0], ci["mae"][1])

        res_stats = analyze_residuals(y[600:], np.full_like(y[600:], y[:600].mean()))
        self.assertIn("shapiro_p", res_stats)
        self.assertIn("pred_corr", res_stats)

        warn = evaluate_binary_warning([0, 0, 1, 1], [0, 1, 1, 0], [0.1, 0.7, 0.8, 0.3])
        self.assertEqual((warn["tn"], warn["fp"], warn["fn"], warn["tp"]), (1, 1, 1, 1))
        self.assertAlmostEqual(warn["precision"], 0.5)
        self.assertAlmostEqual(warn["recall"], 0.5)
        self.assertAlmostEqual(warn["specificity"], 0.5)
        self.assertAlmostEqual(warn["f1"], 0.5)
        self.assertIsNotNone(warn["auc_roc"])
