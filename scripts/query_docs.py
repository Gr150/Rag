#!/usr/bin/env python3
import sys
import os
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.cli.main import main

if __name__ == "__main__":
    sys.argv.insert(1, "query")
    main()
