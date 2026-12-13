import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from modules.launch_util import prepare_temp_directory


class TestTempDirectory(unittest.TestCase):
    def test_cleanup_reclaims_only_completed_fooocus_sessions(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            shared = parent / 'fooocus-session-user'
            shared.mkdir()
            note = shared / 'notes.txt'
            note.write_text('keep')
            legacy = parent / 'old-image.png'
            legacy.write_bytes(b'keep')
            active = Path(prepare_temp_directory(parent, cleanup=True))
            (active / 'preview').touch()
            child_path = subprocess.check_output([
                sys.executable, '-c',
                "import sys; sys.path.insert(0, '.'); from modules.launch_util import prepare_temp_directory; "
                'print(prepare_temp_directory(sys.argv[1], cleanup=False))', str(parent),
            ], text=True)
            stale = Path(child_path.strip())
            (stale / 'preview').touch()

            prepare_temp_directory(parent, cleanup=False)
            self.assertTrue(stale.exists())
            current = Path(prepare_temp_directory(parent, cleanup=True))

            self.assertTrue(current.is_dir())
            self.assertNotEqual(current, active)
            self.assertTrue((active / 'preview').is_file())
            self.assertFalse(stale.exists())
            self.assertEqual(note.read_text(), 'keep')
            self.assertEqual(legacy.read_bytes(), b'keep')

    def test_cleanup_leaves_linked_sessions_outside_the_parent_alone(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent = root / 'shared'
            parent.mkdir()
            outside = Path(prepare_temp_directory(root, cleanup=False))
            keep = outside / 'image.png'
            keep.touch()
            link = parent / 'fooocus-session-link'
            try:
                if os.name == 'nt':
                    import _winapi
                    _winapi.CreateJunction(str(outside), str(link))
                else:
                    link.symlink_to(outside, target_is_directory=True)
            except PermissionError as exc:
                self.skipTest(f'Creating a directory link requires permission: {exc}')
            with patch('psutil.pid_exists', return_value=False):
                prepare_temp_directory(parent, cleanup=True)
            self.assertTrue(link.is_dir())
            self.assertTrue(keep.is_file())
