"""Run the command line: `python -m pampa_photos <command>`, the same as `pampa-photos <command>`."""

from pampa_photos.cli import app

if __name__ == "__main__":
    app(prog_name="pampa-photos")
