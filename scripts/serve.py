"""Start the application from any working folder."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glaucfusion.api.app import main  # noqa: E402

main()
