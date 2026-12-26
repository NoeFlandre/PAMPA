"""A Grid'5000 without ssh for the launcher's tests: sites as local folders, and an OAR that records jobs."""

import itertools
from collections import Counter
from datetime import datetime, timedelta

from pampa_common.dispatch import worksite
from pampa_common.dispatch.grid import GridError
from pampa_common.dispatch.oar import Job
from pampa_common.dispatch.policy import PARIS, Pool

NIGHT = datetime(2026, 11, 17, 22, 0, tzinfo=PARIS)
DAY = datetime(2026, 11, 17, 10, 0, tzinfo=PARIS)
GRES = Pool("nancy", "gres", "L40S", 45, "abaca")
GRUSS = Pool("nancy", "gruss", "A40", 45, "abaca")
MUSA = Pool("sophia", "musa", "H100", 94, "abaca")
CHUC = Pool("lille", "chuc", "A100", 40, "default")


def minutes(count):
    return timedelta(minutes=count)


class FakeGrid:
    """`down` sites do not answer, and `refuse` names the clusters whose jobs OAR refuses.

    `room` is the space left in the homes that are not empty, in GB.
    """

    def __init__(self, root, sites=("nancy", "sophia", "lille")):
        self.root = root
        self.queue = {site: {} for site in sites}
        self.ids = itertools.count(100)
        self.gpus = {site: Counter() for site in sites}
        self.down, self.refuse = set(), set()
        self.submitted, self.cancelled = [], []
        self.ready = True
        self.room = {}

    def _up(self, site):
        if site in self.down:
            raise GridError(f"{site} is down")

    def site(self, name):
        return worksite.WorkSite(self.root / name / "work")

    def jobs(self, site):
        self._up(site)
        return list(self.queue[site].values())

    def free_gpus(self, site):
        self._up(site)
        return self.gpus[site]

    def passes(self, site, check):
        self._up(site)
        return self.ready

    def room_gb(self, site):
        self._up(site)
        return self.room.get(site, 24.0)

    def usage(self, site):
        return "OK"

    def submit(self, site, request):
        self._up(site)
        self.submitted.append((site, request))
        if request.name.rpartition(".")[2] in self.refuse:
            return None
        number = next(self.ids)
        self.add(
            site, Job(number, request.name, "Waiting", request.queue, int(request.walltime.total_seconds()))
        )
        return number

    def cancel(self, site, ids):
        self._up(site)
        self.cancelled.append((site, list(ids)))
        for number in ids:
            self.queue[site].pop(number, None)

    def folder(self, site, root, command, items=()):
        self._up(site)
        return worksite.run(str(self.root / site / root), command, list(items))

    def add(self, site, job):
        self.queue[site][job.id] = job

    def start(self, site, number=None):
        """Start one job of a site, or all of them."""
        for job in list(self.queue[site].values()):
            if number in (None, job.id):
                self.queue[site][job.id] = Job(job.id, job.name, "Running", job.queue, job.walltime_s)

    def end(self, site, number=None):
        for job in list(self.queue[site]):
            if number in (None, job):
                del self.queue[site][job]

    def clusters(self):
        """Where the jobs went, in the order they were submitted."""
        return [f"{site}/{request.name.rpartition('.')[2]}" for site, request in self.submitted]
