"""The corrected archive must render directly, without a recovery override."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from wwdc_repro.redshift.front_tables import front_tables, lost_to_formatting


class ArchivePrecisionTests(unittest.TestCase):
    root = Path(__file__).resolve().parents[1]

    def test_corrected_archive_preserves_original_fields_and_native_exports(self):
        evidence = self.root / 'artifacts/recoveries/condz-seed43'
        update = json.loads((evidence / 'archive_update.json').read_text())
        path = self.root / update['archive']
        original = pd.read_csv(evidence / 'original_front.csv')
        corrected = pd.read_csv(path)
        native = pd.read_csv(evidence / 'rerun_front.csv')
        pd.testing.assert_frame_equal(corrected[original.columns], original)
        self.assertEqual(len(corrected), 23)
        self.assertEqual(corrected.Equation_p60.tolist(), native.equation_p60.tolist())
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         update['corrected_sha256'])
        self.assertEqual(hashlib.sha256((evidence / 'original_front.csv').read_bytes()).hexdigest(),
                         update['original_sha256'])
        entries = json.loads((self.root / 'artifacts/fronts_manifest.json').read_text())
        entry = next(row for row in entries if row['file'] == update['archive'])
        self.assertEqual(entry['sha256'], update['corrected_sha256'])
        self.assertEqual(entry['bytes'], path.stat().st_size)

    def test_appendix_uses_precise_archive_without_special_case(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            front_tables(self.root / 'artifacts/fronts', out)
            report = json.loads((out / 'front_condz.json').read_text())
            rows = [row for row in report['rows']
                    if row['seed'] == 43 and row['length'] == 5]
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertIn('8.434', row['latex'])
            self.assertIn('z', row['latex'])
            self.assertFalse(row['stored_precision_warning'])
            self.assertFalse(lost_to_formatting(row['equation']))
            self.assertEqual(len(report['rows']), 70)
            archive = pd.read_csv(self.root / 'artifacts/fronts/job_results_lgm_tot_p50_cond+z_seed43/pareto_fronts.csv')
            self.assertEqual(row['equation'], archive.iloc[0].Equation_p60)
