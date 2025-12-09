# Wrapper entry for report generation from scripts/
import sys
from pathlib import Path

# Ensure 'src' is importable
ROOT = Path(__file__).resolve().parents[1]
src_path = ROOT / 'src'
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from cli import report as _report

if __name__ == '__main__':
    _report.main()
