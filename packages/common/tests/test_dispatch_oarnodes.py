from pampa_common.dispatch import oarnodes as gpu_probe
from pampa_common.dispatch.oarnodes import count_free

SAMPLE = """network_address: g-1.site
state: Alive
properties: cluster=granite, gpu_model=RTX PRO 6000, drain=NO, maintenance=NO

network_address: g-2.site
state: Alive
jobs: 123
properties: cluster=granite, gpu_model=RTX PRO 6000, drain=NO, maintenance=NO

network_address: g-3.site
state: Dead
properties: cluster=gres, gpu_model=L40S, drain=NO, maintenance=NO

network_address: g-4.site
state: Alive
properties: cluster=gres, gpu_model=L40S, drain=YES, maintenance=NO

network_address: g-5.site
state: Alive
properties: cluster=gres, gpu_model=L40S, drain=NO, maintenance=NO
"""


def test_counts_only_alive_idle_undrained_gpus():
    counts = count_free(SAMPLE)
    assert counts["granite|RTX PRO 6000"] == 1
    assert counts["gres|L40S"] == 1


def test_blank_runs_and_lines_without_a_value_are_ignored():
    text = "\n\nnetwork_address: g-1.site\nnoise\nstate: Alive\n"
    text += "properties: cluster=c, gpu_model=G, drain=NO, maintenance=NO\n\n\n"
    assert count_free(text) == {"c|G": 1}


def test_a_record_without_fields_has_empty_defaults():
    assert gpu_probe.parse_record([]) == {
        "state": "",
        "busy": False,
        "cluster": "",
        "gpu_model": "",
        "drain": "",
        "maintenance": "",
    }


def test_a_value_may_itself_hold_a_colon():
    record = gpu_probe.parse_record(
        ["properties: cluster=c, gpu_model=Tesla: V100, drain=NO, maintenance=NO"]
    )
    assert record["gpu_model"] == "Tesla: V100"


def test_free_gpus_of_one_model_add_up():
    block = "state: Alive\nproperties: cluster=c, gpu_model=G, drain=NO, maintenance=NO\n"
    assert count_free(f"{block}\n{block}") == {"c|G": 2}
