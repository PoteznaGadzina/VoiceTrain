import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from validation.run_evaluation import (
    acceptance_metrics,
    evaluate_dtw,
    evaluate_pitch,
    generate_dataset,
    load_external_recordings,
    evaluate_natural_speech,
    formant_design_baselines,
    parse_praat_textgrid,
    _boundary_error_report,
    _calibration_report,
    summarize_errors,
)


class ValidationFrameworkTests(unittest.TestCase):
    def test_error_summary_uses_finite_reference_errors(self):
        summary = summarize_errors([1.0, 3.0, np.nan])
        self.assertEqual(summary["count"], 2)
        self.assertEqual(summary["median_absolute_error"], 2.0)
        self.assertAlmostEqual(summary["rmse"], np.sqrt(5.0))
        self.assertEqual(summarize_errors([np.nan])["count"], 0)

    def test_acceptance_metrics_distinguish_false_accepts_and_rejections(self):
        report = acceptance_metrics(
            [0.9, 0.8, 0.2], [1.0, 20.0, 2.0], 5.0, 0.5
        )
        self.assertEqual(report["false_accept_count"], 1)
        self.assertEqual(report["unnecessary_rejection_count"], 1)
        self.assertEqual(report["precision"], 0.5)
        self.assertEqual(report["recall"], 0.5)

    def test_calibration_reports_heldout_results_separately_by_data_origin(self):
        observations = [
            {
                "split": split,
                "recording_id": f"{origin}-{split}",
                "data_origin": origin,
                "heuristic_score": score,
                "absolute_error_hz": error,
            }
            for origin in ("synthetic", "external")
            for split, score, error in (
                ("development", 0.8, 1.0),
                ("evaluation", 0.8, 10.0),
            )
        ]

        report = _calibration_report(observations, 5.0, 0.35)

        external = report["heldout_evaluation_by_data_origin"]["external"]
        self.assertEqual(external["development_recording_count"], 1)
        self.assertEqual(external["evaluation_recording_count"], 1)
        self.assertEqual(
            external["heldout_evaluation_at_exploratory_threshold"]["false_accept_count"],
            1,
        )

    def test_dataset_has_nonoverlapping_development_and_evaluation_records(self):
        manifest_path = Path(__file__).resolve().parents[1] / "validation" / "dataset_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        records = generate_dataset(manifest)
        ids = [record["recording_id"] for record, _ in records]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(any(record["evaluation_split"] == "development" for record, _ in records))
        self.assertTrue(any(record["evaluation_split"] == "evaluation" for record, _ in records))
        self.assertTrue(all(record["data_origin"] == "synthetic" for record, _ in records))
        self.assertTrue(all("reference_annotations" in record for record, _ in records))

    def test_external_pitch_annotations_load_and_evaluate_against_audio(self):
        with tempfile.TemporaryDirectory() as directory:
            audio_path = Path(directory) / "reference.wav"
            sample_rate = 16000
            time = np.arange(sample_rate, dtype=np.float32) / sample_rate
            sf.write(audio_path, 0.1 * np.sin(2 * np.pi * 125 * time), sample_rate)
            manifest = {
                "external_recordings": [{
                    "recording_id": "reviewed-pitch-01",
                    "audio_path": str(audio_path),
                    "source": "Locally reviewed test fixture",
                    "license": "Generated for this test",
                    "recording_conditions": {"device": "test-interface", "snr_db": 20},
                    "evaluation_split": "evaluation",
                    "kind": "pitch",
                    "reference_annotations": {
                        "annotation_method": "Known oscillator frequency",
                        "segments": [{
                            "start_s": 0.1,
                            "end_s": 0.9,
                            "f0_hz": 125,
                            "voiced": True,
                        }],
                    },
                }],
            }
            records = load_external_recordings(manifest, directory)
            result = evaluate_pitch(records)

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0][0]["data_origin"], "external")
        self.assertGreater(result["metrics"]["count"], 0)
        self.assertIn("external", result["metrics"]["error_by_data_origin"])
        self.assertIn("test-interface", result["metrics"]["error_by_recording_condition"])

    def test_external_audio_cannot_leak_across_evaluation_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            audio_path = Path(directory) / "shared.wav"
            sf.write(audio_path, np.zeros(16000), 16000)
            recording = {
                "audio_path": str(audio_path),
                "source": "test source",
                "license": "test license",
                "recording_conditions": {"device": "test"},
                "kind": "pitch",
                "reference_annotations": {
                    "annotation_method": "test labels",
                    "segments": [{"start_s": 0, "end_s": 1, "f0_hz": None, "voiced": False}],
                },
            }
            manifest = {
                "external_recordings": [
                    {**recording, "recording_id": "development", "evaluation_split": "development"},
                    {**recording, "recording_id": "heldout", "evaluation_split": "evaluation"},
                ],
            }

            with self.assertRaisesRegex(ValueError, "reused"):
                load_external_recordings(manifest, directory)

    def test_textgrid_and_csv_references_preserve_labels_and_quality_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            audio_path = Path(directory) / "speaker-a.wav"
            grid_path = Path(directory) / "labels.TextGrid"
            csv_path = Path(directory) / "formants.csv"
            sf.write(audio_path, np.zeros(16000), 16000)
            grid_path.write_text(
                'File type = "ooTextFile"\nObject class = "TextGrid"\n'
                'xmin = 0\nxmax = 1\n'
                'tiers? <exists>\nsize = 2\nitem []:\n'
                '    item [1]:\n        class = "IntervalTier"\n'
                '        name = "speech"\n        xmin = 0\n        xmax = 1\n'
                '        intervals: size = 1\n        intervals [1]:\n'
                '            xmin = 0.1\n            xmax = 0.9\n            text = "speech"\n'
                '    item [2]:\n        class = "IntervalTier"\n'
                '        name = "vowel"\n        xmin = 0\n        xmax = 1\n'
                '        intervals: size = 1\n        intervals [1]:\n'
                '            xmin = 0.2\n            xmax = 0.6\n            text = "/a/"\n',
                encoding="utf-8",
            )
            csv_path.write_text(
                "timestamp_s,vowel,f1_hz,f2_hz,f3_hz,annotation_quality,reviewer_id,annotation_confidence\n"
                "0.4,/a/,700,1200,,reviewed,reviewer-02,0.8\n",
                encoding="utf-8",
            )
            manifest = {
                "external_recordings": [{
                    "recording_id": "natural-a-01",
                    "speaker_id": "speaker-a",
                    "audio_path": str(audio_path),
                    "source": "consented local recording",
                    "license": "recording consent",
                    "recording_conditions": {"device": "test-interface", "style": "phrase"},
                    "evaluation_split": "evaluation",
                    "kind": "formant",
                    "reference_annotations": {
                        "annotation_method": "Two reviewers inspected the spectrum in Praat.",
                        "reviewers": ["reviewer-01", "reviewer-02"],
                        "annotation_sources": [
                            {
                                "format": "praat_textgrid",
                                "path": str(grid_path),
                                "tier_roles": {"speech": "speech", "vowel": "vowel"},
                            },
                            {"format": "csv", "path": str(csv_path)},
                        ],
                    },
                }],
            }

            parsed = parse_praat_textgrid(grid_path)
            records = load_external_recordings(manifest, directory)
            record = records[0][0]
            annotation = record["reference_annotations"]

        self.assertEqual(parsed["tiers"][1]["intervals"][0]["label"], "/a/")
        self.assertEqual(annotation["segments"][0]["formants_hz"], [700.0, 1200.0, None])
        self.assertEqual(annotation["segments"][0]["annotation_quality"], "reviewed")
        self.assertEqual(annotation["segments"][0]["reviewer_id"], "reviewer-02")
        self.assertEqual(annotation["segmentations"]["speech"][0]["start_s"], 0.1)
        self.assertEqual(annotation["segments"][0]["timestamp_s"], 0.4)
        self.assertEqual(len(annotation["original_sources"]), 2)

    def test_combined_and_segmentation_only_reference_kinds_load(self):
        with tempfile.TemporaryDirectory() as directory:
            audio_path = Path(directory) / "combined.wav"
            segmentation_audio_path = Path(directory) / "segmentation.wav"
            csv_path = Path(directory) / "combined.csv"
            grid_path = Path(directory) / "segments.TextGrid"
            sf.write(audio_path, np.zeros(16000), 16000)
            sf.write(segmentation_audio_path, np.zeros(16000), 16000)
            csv_path.write_text(
                "timestamp_s,match_tolerance_s,window_duration_s,voiced,f0_hz,vowel,f1_hz,f2_hz,f3_hz\n"
                "0.4,0.01,0.025,true,125,/a/,700,1200,2600\n",
                encoding="utf-8",
            )
            grid_path.write_text(
                'File type = "ooTextFile"\nObject class = "TextGrid"\n'
                'xmin = 0\nxmax = 1\ntiers? <exists>\nsize = 1\nitem []:\n'
                '    item [1]:\n        class = "IntervalTier"\n'
                '        name = "speech"\n        xmin = 0\n        xmax = 1\n'
                '        intervals: size = 1\n        intervals [1]:\n'
                '            xmin = 0.1\n            xmax = 0.9\n            text = "speech"\n',
                encoding="utf-8",
            )
            common = {
                "audio_path": str(audio_path),
                "source": "consented",
                "license": "consent",
                "recording_conditions": {"device": "test"},
                "evaluation_split": "evaluation",
            }
            combined = {
                **common,
                "recording_id": "combined",
                "kind": "pitch_formant",
                "reference_annotations": {
                    "annotation_method": "Manually reviewed CSV.",
                    "annotation_sources": [{"format": "csv", "path": str(csv_path)}],
                },
            }
            segmentation = {
                **common,
                "audio_path": str(segmentation_audio_path),
                "recording_id": "segmentation",
                "kind": "segmentation",
                "reference_annotations": {
                    "annotation_method": "Manually reviewed boundaries.",
                    "annotation_sources": [{
                        "format": "praat_textgrid",
                        "path": str(grid_path),
                        "tier_roles": {"speech": "speech"},
                    }],
                },
            }
            records = load_external_recordings(
                {"external_recordings": [combined, segmentation]}, directory
            )
            natural_report = evaluate_natural_speech(
                [records[1]],
                {"observations": []},
                {"observations": [], "classification_observations": []},
            )

        combined_record = records[0][0]
        segmentation_record = records[1][0]
        reference = combined_record["reference_annotations"]["segments"][0]
        self.assertEqual(reference["f0_hz"], 125.0)
        self.assertEqual(reference["formants_hz"], [700.0, 1200.0, 2600.0])
        self.assertAlmostEqual(reference["start_s"], 0.3875)
        self.assertAlmostEqual(reference["end_s"], 0.4125)
        self.assertEqual(
            combined_record["available_ground_truth_measurements"],
            ["f0_hz", "voiced", "vowel", "formants_hz"],
        )
        self.assertEqual(segmentation_record["reference_annotations"]["segments"], [])
        self.assertEqual(
            segmentation_record["reference_annotations"]["segmentations"]["speech"][0]["label"],
            "speech",
        )
        self.assertEqual(
            natural_report["speech_boundary_evaluation"]["status"], "evaluated"
        )
        self.assertIn(
            "speech", natural_report["speech_boundary_evaluation"]["by_role"]
        )

    def test_point_pitch_csv_requires_tolerance_and_keeps_unvoiced_null(self):
        with tempfile.TemporaryDirectory() as directory:
            audio_path = Path(directory) / "pitch.wav"
            csv_path = Path(directory) / "pitch.csv"
            sf.write(audio_path, np.zeros(16000), 16000)
            csv_path.write_text(
                "timestamp_s,match_tolerance_s,voiced,f0_hz,annotation_quality\n"
                "0.2,0.01,true,125,reviewed\n"
                "0.4,0.01,false,,reviewed\n",
                encoding="utf-8",
            )
            entry = {
                "recording_id": "pitch-csv",
                "audio_path": str(audio_path),
                "source": "consented",
                "license": "consent",
                "recording_conditions": {"device": "test"},
                "evaluation_split": "evaluation",
                "kind": "pitch",
                "reference_annotations": {
                    "annotation_method": "Two independent manual annotations.",
                    "annotation_sources": [{"format": "csv", "path": str(csv_path)}],
                },
            }
            records = load_external_recordings(
                {"external_recordings": [entry]}, directory
            )

        segments = records[0][0]["reference_annotations"]["segments"]
        self.assertEqual(segments[0]["timestamp_s"], 0.2)
        self.assertEqual(segments[0]["match_tolerance_s"], 0.01)
        self.assertEqual(segments[1]["voiced"], False)
        self.assertIsNone(segments[1]["f0_hz"])

    def test_conflicting_reviewer_pitch_references_remain_unresolved(self):
        with tempfile.TemporaryDirectory() as directory:
            audio_path = Path(directory) / "pitch.wav"
            csv_path = Path(directory) / "pitch.csv"
            sf.write(audio_path, np.zeros(16000), 16000)
            csv_path.write_text(
                "timestamp_s,match_tolerance_s,voiced,f0_hz,reviewer_id\n"
                "0.2,0.01,true,125,reviewer-01\n"
                "0.2,0.01,true,250,reviewer-02\n",
                encoding="utf-8",
            )
            entry = {
                "recording_id": "disputed-pitch",
                "audio_path": str(audio_path),
                "source": "consented",
                "license": "consent",
                "recording_conditions": {"device": "test"},
                "evaluation_split": "evaluation",
                "kind": "pitch",
                "reference_annotations": {
                    "annotation_method": "Independent manual annotations.",
                    "annotation_sources": [{"format": "csv", "path": str(csv_path)}],
                },
            }
            records = load_external_recordings(
                {"external_recordings": [entry]}, directory
            )
            record = records[0][0]
            report = evaluate_natural_speech(
                records,
                {"observations": []},
                {"observations": [], "classification_observations": []},
            )

        reference = record["reference_annotations"]["segments"][0]
        self.assertFalse(reference["reference_available"])
        self.assertEqual(len(reference["reviewer_annotations"]), 2)
        self.assertEqual(
            report["reviewer_disagreement"]["unresolved_pitch_reference_count"], 1
        )

    def test_external_speakers_cannot_cross_development_and_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f"take-{i}.wav" for i in range(2)]
            for path in paths:
                sf.write(path, np.zeros(16000), 16000)
            shared = {
                "speaker_id": "speaker-01",
                "source": "test",
                "license": "test",
                "recording_conditions": {"device": "test"},
                "kind": "pitch",
                "reference_annotations": {
                    "annotation_method": "test labels",
                    "segments": [{"start_s": 0, "end_s": 1, "f0_hz": None, "voiced": False}],
                },
            }
            entries = [
                {
                    **shared, "recording_id": "dev", "audio_path": str(paths[0]),
                    "evaluation_split": "development",
                },
                {
                    **shared, "recording_id": "eval", "audio_path": str(paths[1]),
                    "evaluation_split": "evaluation",
                },
            ]

            with self.assertRaisesRegex(ValueError, "both development and evaluation"):
                load_external_recordings({"external_recordings": entries}, directory)

    def test_natural_report_explicitly_marks_missing_references(self):
        report = evaluate_natural_speech(
            [],
            {"observations": []},
            {"observations": [], "classification_observations": []},
        )

        self.assertEqual(report["status"], "not_evaluated_no_external_references")
        self.assertEqual(report["dataset"]["recording_count"], 0)
        self.assertEqual(report["pitch"]["coverage"], None)
        self.assertEqual(report["formants"]["f3"]["reference_count"], 0)
        self.assertIsNone(report["vowel_classification"]["classification_coverage"])
        self.assertEqual(
            report["alignment"]["status"],
            "not_evaluated_without_reviewed_alignment_pairs",
        )

    def test_external_vowel_baselines_never_fall_back_to_synthetic(self):
        synthetic = {
            "kind": "formant",
            "data_origin": "synthetic",
            "evaluation_split": "development",
            "reference_annotations": {
                "segments": [{
                    "vowel": "/a/",
                    "formants_hz": [700.0, 1200.0, 2600.0],
                }],
            },
        }
        external = {
            "kind": "formant",
            "data_origin": "external",
            "evaluation_split": "evaluation",
            "reference_annotations": {"segments": []},
        }
        records = [(synthetic, np.zeros(1)), (external, np.zeros(1))]

        self.assertEqual(formant_design_baselines(records, "external"), {})
        self.assertIn("vowel_a", formant_design_baselines(records, "synthetic"))

    def test_boundary_report_requires_overlap_and_reports_unmatched_segments(self):
        report = _boundary_error_report(
            [{"start_s": 1.0, "end_s": 2.0}, {"start_s": 3.0, "end_s": 4.0}],
            [{"start_s": 1.1, "end_s": 2.2}, {"start_s": 5.0, "end_s": 6.0}],
        )

        self.assertEqual(report["matched_segment_count"], 1)
        self.assertEqual(report["missed_reference_count"], 1)
        self.assertEqual(report["unmatched_prediction_count"], 1)
        self.assertAlmostEqual(
            report["start_boundary_absolute_error_s"]["mean_absolute_error"], 0.1
        )

    def test_alignment_benchmark_measures_boundaries_and_rejects_pathological_warp(self):
        report = evaluate_dtw()
        identical = next(case for case in report["cases"] if case["case"] == "identical")
        stretched = next(
            case for case in report["cases"] if case["case"] == "two-times-duration"
        )
        self.assertEqual(identical["segment_boundary_error_frames"]["median_absolute_error"], 0)
        self.assertEqual(stretched["segment_boundary_error_frames"]["median_absolute_error"], 0.5)
        self.assertTrue(report["pathological_alignment_rejected"])
        self.assertEqual(report["false_alignment_of_unrelated_segments"], 0)


if __name__ == "__main__":
    unittest.main()
