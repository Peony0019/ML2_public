r"""Compatibility forwarder to new CLI location.

This module now forwards to `src/cli/rl_stress.py`.
"""
from cli.rl_stress import main

if __name__ == '__main__':
    main()
