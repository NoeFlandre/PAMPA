"""The oarsub lines of the Corpus jobs, as docs/grid5000.md gives them."""

LOGS = "-O pampa-logs/PAMPA-Corpus/%jobid%.out -E pampa-logs/PAMPA-Corpus/%jobid%.err"
SCRIPTS = "~/pampa-src/scripts/g5k"


def _line(options: str, settings: str, script: str) -> str:
    return f'oarsub -q abaca {options} {LOGS} "{settings} bash {SCRIPTS}/{script}"'


def cpu(*command: str) -> str:
    """A job without a GPU: `cpu([settings,] script)`."""
    *settings, script = command
    return _line("-p 'gpu_count=0' -l host=1,walltime=6:00", " ".join(settings), script)


def gpu(*command: str) -> str:
    """A job on one GPU: `gpu([settings,] script)`."""
    *settings, script = command
    return _line("-l gpu=1,walltime=1:00", " ".join(settings), script)


def dispatch(config: str) -> str:
    """The launcher with one of the package's configurations, as its header gives it."""
    return f"bash ~/pampa-repo/packages/common/scripts/dispatch_job.sh start ~/pampa-src/configs/{config}"
