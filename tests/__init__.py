"""Test package.  Adds the repository root to ``sys.path`` so the ``anim``
package is importable regardless of how the tests are launched."""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
