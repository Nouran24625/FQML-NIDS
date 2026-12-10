"""Every E0 table and chart from results/results_log.csv (EVAL-4). The code is in fqml/eval/e0_tables.py.

    python scripts/make_e0_tables.py [--log results/results_log.csv] [--out results/e0_tables]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # run from anywhere, without installing

from fqml.eval.e0_tables import main  # noqa: E402

if __name__ == "__main__":
    main()
