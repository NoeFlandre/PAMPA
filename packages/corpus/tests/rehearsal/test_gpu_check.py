"""The check of the GPU jobs against the published Corpus, and of a version with its vectors."""

from lines import cpu, gpu


def test_published_sentences_are_translated_and_embedded_again(corpus):
    corpus.job(cpu("convert_model.sh"))
    corpus.job(cpu("gpu_check_job.sh plan --release v5.3 --sentences 20"))
    before = corpus.job(gpu("translate_job.sh"))
    assert "8 shards translated" in before.output()
    corpus.job(gpu("embed_job.sh"))
    assert corpus.job(cpu("gpu_check_job.sh report")).output().count("PASS") == 6
    corpus.job(cpu("gpu_check_job.sh clear"))
    assert [
        path for path in corpus.hub.bucket_files("NoeFlandre/georeset-translation", "") if "check" in path
    ] == []
    assert corpus.hub.pull_requests("NoeFlandre/PAMPA-Corpus") == ["refs/pr/1"]


def test_the_report_fails_when_no_gpu_job_ran(corpus):
    corpus.job(cpu("gpu_check_job.sh plan --release v5.3 --sentences 20"))
    report = corpus.cluster.run(corpus.cluster.submit(cpu("gpu_check_job.sh report")))
    assert report.status == 1
    assert "FAIL: sentences translated: 0.0000" in report.output()


def test_a_version_is_checked_with_its_vectors(corpus):
    job = corpus.cluster.run(corpus.cluster.submit(cpu("crosscheck_job.sh v5.3")))
    assert "every relevant text has one vector" in job.output()
    assert job.output().rstrip().splitlines()[-1].endswith("skipped")
