import unittest
from unittest.mock import patch

from app.dialogs import build_diagnostic_report


class DiagnosticReportTests(unittest.TestCase):
    def test_report_lists_configuration_calibration_and_recent_errors(self):
        report = build_diagnostic_report(
            {
                "input_device_index": None,
                "output_device_index": 2,
                "pitch_min": 65,
                "pitch_max": 800,
                "formant_ceiling": 5500,
                "minimum_formant_reliability": 0.35,
            },
            [{"index": 2, "name": "USB audio", "input_channels": 1, "output_channels": 2}],
            ["Audio playback: device disconnected"],
        )
        self.assertIn("USB audio", report)
        self.assertIn("librosa YIN", report)
        self.assertIn("not calibrated as probability", report)
        self.assertIn("Audio playback: device disconnected", report)
        self.assertIn("Praat Burg", report)

    def test_missing_optional_formant_dependency_is_explained(self):
        with patch("app.dialogs.HAS_PARSELMOUTH", False):
            report = build_diagnostic_report({}, [])
        self.assertIn("No substitute is used", report)
        self.assertIn("F1/F2/F3 extraction", report)


if __name__ == "__main__":
    unittest.main()
