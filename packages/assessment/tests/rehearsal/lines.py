"""The lines that start the Assessment jobs, as the headers of the scripts give them."""

LOGS = "-O pampa-logs/PAMPA-Assessment/%jobid%.out -E pampa-logs/PAMPA-Assessment/%jobid%.err"


def cpu(script: str, settings: str = "") -> str:
    """A job without a GPU: `script` holds its arguments, `settings` the variables in front."""
    command = f"{settings} bash gr-eval/code/scripts/g5k/{script}"
    return f'oarsub -q abaca -p gpu_count=0 -l core=4,walltime=4:00 {LOGS} "{command}"'


def gpu(script: str, settings: str = "") -> str:
    """The same on one GPU."""
    return cpu(script, settings).replace("-p gpu_count=0 -l core=4", "-l gpu=1")


def launcher(root: str = "gr-eval") -> str:
    """The line that starts the launcher of a root, on the frontend."""
    return f"GR_ROOT={root} bash gr-eval/code/scripts/g5k/dispatch.sh start"
