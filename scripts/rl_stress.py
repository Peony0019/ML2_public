# Wrapper entry for RL stress run from scripts/
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
src_path = ROOT / 'src'
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from cli import rl_stress as _stress

if __name__ == '__main__':
    _stress.main()
