"""Editable project launcher; inference and execution stay in TabulAIrity."""
from pathlib import Path
from tabulairity.workbench import project_cli
if __name__ == '__main__':
    project_cli(Path(__file__).resolve().parent)
