import sys
from pathlib import Path

# Make the ``stylematch`` package importable when running pytest from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
import tempfile

# Tests must not depend on trained models a developer keeps in models/:
# point the classifier at an empty folder (tests that need models set their own).
os.environ["STYLEMATCH_MODEL_DIR"] = tempfile.mkdtemp(prefix="stylematch_no_models_")
