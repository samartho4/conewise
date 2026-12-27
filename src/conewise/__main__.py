"""``python -m conewise`` is the same as the ``conewise`` command."""

import sys

from .cli import main

sys.exit(main())
