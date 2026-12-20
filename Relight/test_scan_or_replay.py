"""Exercise the capture supervisor without starting the SDK or touching scan output."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import scan_or_replay as supervisor


class CaptureTest(unittest.TestCase):
    def simulate(self, scenario):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ), \
                patch.object(supervisor, 'SCAN', Path(folder)), \
                patch.object(supervisor, 'time') as clock, \
                patch.object(supervisor, 'subprocess') as proc:
            proc.TimeoutExpired = subprocess.TimeoutExpired
            proc.run.return_value.returncode = int(scenario == 'absent')
            if scenario == 'timeout':
                proc.run.side_effect = subprocess.TimeoutExpired('probe', 12)
            camera = proc.Popen.return_value.__enter__.return_value
            camera.poll.return_value = None if scenario == 'stalled' else 0
            camera.wait.return_value = 1 if scenario == 'crash' else 0
            clock.time.side_effect = [0, 600 if scenario == 'finished' else 21, 21]
            proc.call.return_value = 0
            self.assertEqual(supervisor.run(), 0)
            self.assertEqual(camera.terminate.called, scenario == 'stalled')
            self.assertEqual(proc.Popen.called, scenario not in ('absent', 'timeout'))
            if scenario == 'finished':
                proc.call.assert_not_called()
            else:
                proc.call.assert_called_once()
                command = proc.call.call_args.args[0]
                self.assertEqual(Path(command[command.index('--replay')+1]).name,
                                 'fr1_room_52full.npz')

    def test_capture(self):
        for scenario in ('absent', 'timeout', 'stalled', 'crash', 'finished'):
            with self.subTest(scenario=scenario):
                self.simulate(scenario)


if __name__ == '__main__':
    unittest.main()
