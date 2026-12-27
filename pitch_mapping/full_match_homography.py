"""Compatibility entry point for the reusable camera mapping workflow."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from match_geometry import main
if __name__=="__main__":
    main(preview=False,export_only=False)
