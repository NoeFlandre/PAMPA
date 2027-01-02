"""The check of the GPU jobs against the published Corpus, and of a version with its vectors."""

from lines import cpu, dispatch, gpu
from pampa_common.dispatch.launcher import GAPS


def test_published_sentences_are_translated_and_embedded_again(corpus):
    corpus.job(cpu("convert_model.sh"))
    corpus.job(cpu("gpu_check_job.sh plan --revision v5.3 --sample 20"))
    before = corpus.job(gpu("translate_job.sh"))
    assert "8 shards translated" in before.output()
    corpus.job(gpu("embed_job.sh"))
    assert corpus.job(cpu("gpu_check_job.sh report")).output().count("PASS") == 6
    corpus.job(cpu("gpu_check_job.sh clear"))
    assert [
        path for path in corpus.hub.bucket_files("NoeFlandre/georeset-translation", "") if "check" in path
    ] == []
    assert corpus.hub.pull_requests("NoeFlandre/PAMPA-Corpus") == ["refs/pr/1"]


def test_the_embedding_is_checked_in_its_own_bucket_while_a_release_uses_the_other(corpus):
    release, mine = "NoeFlandre/georeset-embeddings", "EMBED_BUCKET=NoeFlandre/check"
    shard = corpus.hub.bucket(release) / "work/embeddings/00000.parquet"
    shard.parent.mkdir(parents=True)
    shard.write_bytes(b"work of a release")
    corpus.job(cpu("convert_model.sh"))
    corpus.job(cpu(mine, "gpu_check_job.sh plan --revision v5.3 --sample 20"))
    corpus.job(gpu("translate_job.sh"))
    corpus.job(gpu(mine, "embed_job.sh"))
    assert corpus.job(cpu(mine, "gpu_check_job.sh report")).output().count("PASS") == 6
    corpus.job(cpu(mine, "gpu_check_job.sh clear"))
    assert corpus.hub.bucket_files("NoeFlandre/check", "") == []
    assert corpus.hub.bucket_files(release, "") == ["work/embeddings/00000.parquet"]


def test_the_report_fails_when_no_gpu_job_ran(corpus):
    corpus.job(cpu("gpu_check_job.sh plan --revision v5.3 --sample 20"))
    report = corpus.cluster.run(corpus.cluster.submit(cpu("gpu_check_job.sh report")))
    assert report.status == 1
    assert "FAIL: sentences translated: 0.0000" in report.output()


def test_a_version_is_checked_with_its_vectors(corpus):
    job = corpus.cluster.run(corpus.cluster.submit(cpu("crosscheck_job.sh v5.3")))
    assert "every relevant text has one vector" in job.output()
    assert job.output().rstrip().splitlines()[-1].endswith("skipped")


def test_the_launcher_goes_on_after_a_kill_and_gives_the_broken_shard_up(corpus):
    free = "\nstate: Alive\nproperties: cluster=gres, gpu_model=L40S, drain=NO, maintenance=NO\n"
    (corpus.cluster.root / "oarnodes-nancy").write_text(free * 2)
    corpus.job(cpu("convert_model.sh"))
    corpus.job(cpu("gpu_check_job.sh plan --revision v5.3 --sample 20 --broken"))
    killed = corpus.cluster.run(corpus.cluster.submit(dispatch("translate.toml")), kill_at="pampa-corpus")
    assert killed.status == -9
    corpus.cluster.run_queue()
    launchers = [job for job in corpus.cluster.jobs() if job.name == "translate.launcher"]
    assert launchers[1].status == GAPS, launchers[1].output()
    assert "given up, tried again by the next start: check/broken\n" in launchers[1].output()
    embedding = corpus.cluster.run(corpus.cluster.submit(dispatch("embed.toml")))
    assert embedding.status == 0, embedding.output()
    report = corpus.cluster.run(corpus.cluster.submit(cpu("gpu_check_job.sh report")))
    assert report.output().count("PASS") == 6
    corpus.cluster.run(corpus.cluster.submit(cpu("gpu_check_job.sh clear")))
    assert not [
        path for path in corpus.hub.bucket_files("NoeFlandre/georeset-translation", "") if "check" in path
    ]
