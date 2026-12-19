import json
import subprocess
import unittest
from pathlib import Path


class ComposeTests(unittest.TestCase):
    def test_webtop_exposes_https_only_on_loopback(self):
        root = Path(__file__).resolve().parent
        self.assertTrue((root / 'compose.yaml').is_file(), 'Compose do Webtop ainda não foi criado')
        config = json.loads(subprocess.check_output(['docker', 'compose', 'config', '--format', 'json'], cwd=root))
        svc = config['services']['webtop']
        self.assertEqual([(p['host_ip'], p['published'], p['target']) for p in svc['ports']], [('127.0.0.1', '3301', 3001)])
        self.assertFalse(svc.get('privileged', False))
        self.assertFalse(svc.get('security_opt'))
        self.assertEqual({v['target'] for v in svc['volumes']}, {'/config', '/workspace'})
        self.assertTrue((root / svc['build']['dockerfile']).is_file())


if __name__ == '__main__':
    unittest.main()
