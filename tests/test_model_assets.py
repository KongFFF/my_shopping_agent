import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from shopping_agent.model_assets import inspect


class ModelAssetTests(unittest.TestCase):
    def test_known_hash_detects_modified_file(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory);(p/'config.json').write_bytes(b'{}')
            entry={'endpoint':'SFT300','format':'merged_inference_model','download_url':None,
                   'known_file_sha256':{'config.json':hashlib.sha256(b'{}').hexdigest()}}
            self.assertEqual(inspect(entry,p,'inference')['known_hashes_checked'],1)
            (p/'config.json').write_bytes(b'{"changed":true}')
            with self.assertRaises(ValueError):inspect(entry,p,'inference')

    def test_checkpoint_purpose_and_missing_files_are_not_identity_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            entry={'endpoint':'B800','format':'verl_global_step_checkpoint','download_url':None,'known_file_sha256':None}
            p=Path(directory)/'global_step_800';p.mkdir()
            result=inspect(entry,p,'resume')
            self.assertEqual(result['status'],'failed')
            self.assertIn('actor/optim_world_size_1_rank_0.pt',result['missing'])
            with self.assertRaises(ValueError):inspect(entry,p,'inference')
            with self.assertRaises(ValueError):inspect(entry,p.with_name('global_step_500'),'export')

    def test_release_catalog_does_not_promise_private_backup_downloads(self):
        catalog=json.loads((ROOT/'assets/models.json').read_text(encoding='utf-8'))
        self.assertEqual(len(catalog['endpoints']),10)
        for entry in catalog['endpoints']:
            self.assertEqual(entry['availability'],'private_backup_not_publicly_distributed')
            self.assertIsNone(entry['download_url'])
            self.assertTrue(entry['expected_local_path'].startswith('assets/models/'))
        sources=json.loads((ROOT/'provenance/model_hash_sources.json').read_text(encoding='utf-8'))['records']
        self.assertEqual({x['endpoint'] for x in sources},{a+str(s) for a in 'BC' for s in [500,650,800]})
        for source in sources:
            entry=next(x for x in catalog['endpoints'] if x['endpoint']==source['endpoint'])
            self.assertEqual(entry['known_file_sha256']['actor/model_world_size_1_rank_0.pt'],source['actor_model_sha256'])


if __name__=='__main__':unittest.main()
