"""Regression checks for the demo API. Run: python -m unittest tests.test_api -v.

Install test dependencies first: pip install -r requirements-dev.txt.
"""

import json
import unittest
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from student_performance import api
from student_performance.engine import get_engine
from student_performance.features import FEATURE_ORDER_REG


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(api.app)
        cls.payload = cls.client.get("/api/student-detail/491").json()

    def test_health_and_page(self):
        self.assertTrue(self.client.get("/api/health").json()["models_loaded"])
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn('lang="vi"', response.text)

    def test_model_summary_matches_published_experiment(self):
        response = self.client.get("/api/models-summary")
        self.assertEqual(response.status_code, 200)
        summary = response.json()
        regression = {row["model"]: row for row in summary["regression"]}
        self.assertEqual(regression["Linear Regression (sklearn)"]["r2_test"], 0.2817)
        self.assertEqual(regression["Self-Implemented LR (GD)"]["r2_test"], 0.2486)
        self.assertEqual(regression["Self-Implemented LR (GD)"]["r2_cv"], "Chưa tính riêng")
        self.assertEqual([row["model"] for row in summary["classification_rank"] if row["best"]],
                         ["Logistic Regression"])

    def test_each_model_matches_its_comparison(self):
        names = {
            "Linear Regression (Scratch GD)": "Linear Regression (Scratch GD)",
            "Linear Regression (sklearn)": "Linear Regression (sklearn OLS)",
            "Ridge Regression": "Ridge Regression",
            "Random Forest": "Random Forest Regressor",
        }
        for selected, comparison in names.items():
            with self.subTest(model=selected):
                response = self.client.post("/api/predict", json={**self.payload, "selected_model": selected})
                self.assertEqual(response.status_code, 200)
                result = response.json()
                self.assertEqual(result["predicted_gpa3"], result["model_comparison"][comparison])
                self.assertGreaterEqual(result["predicted_gpa3"], 0)
                self.assertLessEqual(result["predicted_gpa3"], 4)

    def test_unknown_model_rejected_instead_of_silent_fallback(self):
        response = self.client.post("/api/predict", json={**self.payload, "selected_model": "missing-model"})
        self.assertEqual(response.status_code, 422)

    def test_zero_drl_is_preserved_and_only_none_uses_average(self):
        response = self.client.post("/api/predict", json={**self.payload, "Diem_Ren_Luyen_K3": 0})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["features_summary"]["drl_eval"], 0)
        self.assertEqual(response.json()["rank_details"]["drl_rank"], "Yếu")
        response = self.client.post("/api/predict", json={**self.payload, "Diem_Ren_Luyen_K3": None})
        self.assertEqual(response.status_code, 200)
        expected = round((self.payload["Diem_Ren_Luyen_K1"] + self.payload["Diem_Ren_Luyen_K2"]) / 2, 1)
        self.assertEqual(response.json()["features_summary"]["drl_eval"], expected)

    def test_invalid_gpa_rejected(self):
        for gpa in (-0.1, 4.01, None):
            with self.subTest(gpa=gpa):
                response = self.client.post("/api/predict", json={**self.payload, "gpa1": gpa})
                self.assertEqual(response.status_code, 422)

    def test_out_of_range_and_non_finite_inputs_rejected_with_422(self):
        invalid_fields = [
            ("Tin_Chi_K1", -1),
            ("Tin_Chi_K1", 31),
            ("So_Gio_Tu_Hoc_K1", -0.1),
            ("So_Gio_Tu_Hoc_K1", 60.1),
            ("So_Lan_Tham_Gia_HD_K1", -1),
            ("So_Lan_Tham_Gia_HD_K1", 21),
            ("Diem_Ren_Luyen_K1", -1),
            ("Diem_Ren_Luyen_K1", 101),
            ("Tin_Chi_K3", 31),
            ("Diem_Ren_Luyen_K3", 101),
        ]
        for field, value in invalid_fields:
            with self.subTest(field=field, value=value):
                response = self.client.post("/api/predict", json={**self.payload, field: value})
                self.assertEqual(response.status_code, 422)

        for non_finite in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(non_finite=non_finite):
                raw_body = json.dumps({**self.payload, "gpa1": non_finite})
                response = self.client.post(
                    "/api/predict",
                    content=raw_body,
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(response.status_code, 422)

    def test_engine_direct_call_rejects_unknown_model(self):
        with self.assertRaises(ValueError):
            get_engine().predict_student(self.payload, selected_model="missing-model")

    def test_equation_and_leave_metrics_present(self):
        eq = self.client.get("/api/equation")
        self.assertEqual(eq.status_code, 200)
        eq_data = eq.json()
        self.assertEqual(len(eq_data["weights"]), len(FEATURE_ORDER_REG))
        self.assertIn("ŷ_GPA3 =", eq_data["equation_preview"])

        summary = self.client.get("/api/models-summary").json()
        leave_rows = {row["model"]: row for row in summary["classification_leave"]}
        self.assertIn("Gradient Boosting", leave_rows)
        self.assertAlmostEqual(leave_rows["Gradient Boosting"]["precision"], 0.5)
        self.assertAlmostEqual(leave_rows["Gradient Boosting"]["recall"], 0.2222)

    def test_invalid_filter_and_student_id_rejected(self):
        self.assertEqual(
            self.client.get("/api/test-samples", params={"filter_result": "invalid"}).status_code,
            422,
        )
        for bad_id in (0, -1):
            with self.subTest(stud_id=bad_id):
                self.assertEqual(self.client.get(f"/api/student-detail/{bad_id}").status_code, 422)

    def test_search_is_literal_and_empty_state_is_page_one(self):
        for search in ("[", ".*", "999999"):
            with self.subTest(search=search):
                response = self.client.get("/api/test-samples", params={"search": search, "page": 999})
                self.assertEqual(response.status_code, 200)
                result = response.json()
                self.assertEqual(result["records"], [])
                self.assertEqual(result["pagination"]["page"], 1)
                self.assertEqual(result["pagination"]["total_pages"], 1)

    def test_search_filter_and_page_clamping(self):
        response = self.client.get("/api/test-samples", params={"page": 999})
        result = response.json()
        self.assertEqual(result["pagination"]["page"], result["pagination"]["total_pages"])
        self.assertTrue(result["records"])
        response = self.client.get("/api/test-samples", params={"filter_result": "LỆCH"})
        self.assertTrue(all(row["Ket_Qua_Hoc_Luc"] == "LỆCH" for row in response.json()["records"]))
        response = self.client.get("/api/test-samples", params={"search": "491"})
        self.assertEqual([row["stud_id"] for row in response.json()["records"]], [491])

    def test_empty_comparison_file_has_serializable_summary(self):
        frame = pd.DataFrame(columns=["stud_id", "Ket_Qua_Hoc_Luc", "Do_Lech_GPA"])
        with patch.object(api.pd, "read_csv", return_value=frame):
            response = self.client.get("/api/test-samples")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["summary"]["total_test_students"], 0)
        self.assertEqual(response.json()["summary"]["mean_gpa_error"], 0)

    def test_student_detail_preserves_zero_semester_three_values(self):
        frame = pd.read_csv(api.DATASET_CSV).iloc[:1].copy()
        student_id = int(frame.iloc[0]["stud_id"])
        frame.loc[:, "Tin_Chi_K3"] = 0
        frame.loc[:, "Diem_Ren_Luyen_K3"] = 0
        with patch.object(api.pd, "read_csv", return_value=frame):
            response = self.client.get(f"/api/student-detail/{student_id}")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["Tin_Chi_K3"], 0)
        self.assertEqual(response.json()["Diem_Ren_Luyen_K3"], 0)

    def test_missing_student_and_downloads(self):
        self.assertEqual(self.client.get("/api/student-detail/999999").status_code, 404)
        for path in ("/download/report", "/download/compare-csv"):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                self.assertIn("attachment", response.headers["content-disposition"])


if __name__ == "__main__":
    unittest.main()
