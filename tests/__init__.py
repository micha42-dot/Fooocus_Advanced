from unittest.mock import patch

# Application imports during discovery must see Fooocus arguments on CPU-only machines.
with patch('sys.argv', ['fooocus-tests', '--always-cpu']):
    import args_manager
