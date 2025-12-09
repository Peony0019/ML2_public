r"""CLI: Generate consolidated HTML report from results/

Moved from `src/generate_report.py` to `src/cli/report.py`.
"""
import sys
from pathlib import Path

# make project src importable when running directly
if 'src' not in sys.path:
    sys.path.insert(0, 'src')

import generate_report as _impl


def main():
    _impl.main()


if __name__ == '__main__':
    main()
