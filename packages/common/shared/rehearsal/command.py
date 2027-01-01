"""Starts one fake command: `command.py NAME ARGS...`.

Python keeps the compiled code of what a script imports, never of the script itself. So the commands are in a
module, and this is the script.
"""

import sys

import commands

if __name__ == "__main__":
    commands.main(*sys.argv[1:])
