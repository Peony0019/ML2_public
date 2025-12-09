r"""Compatibility forwarder to new CLI location.

This module now forwards to `src/cli/rl_short.py`.
"""
from cli.rl_short import main

if __name__ == '__main__':
    main()
