import math

import pytest

from pampa_common.dispatch.storage import room_gb

HEAD = """Disk quotas for user me (uid 1234):
     Filesystem  blocks   quota   limit   grace   files   quota   limit   grace
"""


@pytest.mark.parametrize(
    ("printed", "room"),
    [
        (f"{HEAD}nfs:/home/me 9000000  25000000 100000000           12345       0       0\n", 16.0),
        (f"{HEAD}nfs:/home/me 26500000* 25000000 100000000   6days   12345       0       0\n", -1.5),
        (f"{HEAD}nfs:/a 24000000 25000000 1 1 0 0\nnfs:/b 5000000 25000000 1 1 0 0\n", 1.0),
        (f"{HEAD}nfs:/a 24000000 0 0 1 0 0\nnfs:/b 5000000 25000000 1 1 0 0\n", 20.0),
        ("Disk quotas for user me (uid 1234): none\n", math.inf),
        (HEAD, None),
        ("bash: quota: command not found", None),
        ("", None),
    ],
)
def test_the_room_is_what_is_left_under_the_soft_limit_of_the_fullest_file_system(printed, room):
    assert room_gb(printed) == room
