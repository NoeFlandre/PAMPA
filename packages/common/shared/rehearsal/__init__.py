"""A fake Grid'5000 and a fake Hugging Face Hub, in one folder, to run the job scripts for real in the tests.

`cluster` holds the sites, their homes, OAR's queue and the commands a node has. `hub` holds the
repositories and the buckets. `inside/` is what a job's Python finds first: it swaps the Hub client for the
fake one and stands in for the GPU libraries. This is the only copy: each package's tests/rehearsal/rehearsal
is a link to it.
"""
