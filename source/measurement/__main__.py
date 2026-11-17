"""Umożliwia uruchomienie modułu przez: ``python -m measurement ...``."""
import sys
from .runner import main

if __name__ == "__main__":
    sys.exit(main())
