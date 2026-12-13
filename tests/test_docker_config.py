from pathlib import Path
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]


class TestDockerConfig(unittest.TestCase):
    def test_docker_and_podman_run_the_image_built_from_this_checkout(self):
        image = yaml.safe_load((ROOT / 'docker-compose.yml').read_text())['services']['app']['image']
        self.assertEqual(image, 'ghcr.io/micha42-dot/fooocus_advanced:edge')
        guide = (ROOT / 'docker.md').read_text(encoding='utf-8')
        for engine in ('docker', 'podman'):
            commands = guide.split(f'{engine} build -t {image} .\n', 1)[1].split('```', 1)[0].strip()
            self.assertTrue(commands.startswith(f'{engine} run '))
            self.assertEqual(commands.splitlines()[-1], image)

    def test_gradio_compatibility_override_follows_main_install(self):
        dockerfile = (ROOT / 'Dockerfile').read_text(encoding='utf-8')
        main_install = 'pip install --no-cache-dir -r /tmp/requirements_docker.txt'
        compatibility_install = (
            'pip install --force-reinstall --no-cache-dir '
            'Jinja2==3.1.3 "starlette<1.0.0"'
        )

        self.assertIn(compatibility_install, dockerfile)
        self.assertGreater(
            dockerfile.index(compatibility_install),
            dockerfile.index(main_install),
        )

    def test_compose_bypasses_proxies_for_gradio_self_check(self):
        compose = yaml.safe_load(
            (ROOT / 'docker-compose.yml').read_text(encoding='utf-8')
        )
        environment = compose['services']['app']['environment']

        self.assertIn('NO_PROXY=localhost,127.0.0.1,::1', environment)
        self.assertIn('HTTP_PROXY=', environment)
        self.assertIn('HTTPS_PROXY=', environment)

    def test_entrypoint_repairs_mounts_and_drops_root(self):
        entrypoint = (ROOT / 'entrypoint.sh').read_text(encoding='utf-8')

        self.assertIn('ln -sfn "$DATADIR/$1" "$ORIGINALDIR/$1"', entrypoint)
        self.assertIn('chown -R "$APP_USER:$APP_GROUP"', entrypoint)
        self.assertIn(
            'exec gosu "$APP_USER:$APP_GROUP" python launch.py "$@"',
            entrypoint,
        )


if __name__ == '__main__':
    unittest.main()
