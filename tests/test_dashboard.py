"""Kiểm tra giao diện khi đã cài các thư viện tuỳ chọn."""
from pathlib import Path
from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("streamlit") and find_spec("matplotlib"),
                     "Cần cài requirements.txt để chạy test giao diện")
class DashboardTests(unittest.TestCase):
    def test_classical_and_measurement(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "dashboard.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        app.sidebar.slider[0].set_value(10).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(len(app.sidebar.slider), 11)
        app.sidebar.radio[0].set_value("Benchmark classical").run()
        app.number_input[0].set_value(2)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(len(app.session_state["benchmark_rows"]), 45)
        self.assertEqual(len(app.dataframe[0].value), 45)
