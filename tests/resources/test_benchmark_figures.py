"""Check that the published SVGs can be regenerated from the archived measurements."""

import csv
import json
import runpy
import shutil
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree


def test_oisst_charts_reproduce_from_records(repo_root: Path, tmp_path: Path):
    source = repo_root / "benchmarks" / "oisst-8core"
    with (source / "runs.csv").open() as fp:
        groups = Counter((r["case"], r["output"]) for r in csv.DictReader(fp))
    assert len(groups) == 16 and set(groups.values()) == {3}

    archive = shutil.copytree(source, tmp_path / "benchmarks" / "oisst-8core")
    output = tmp_path / "docs" / "figures"
    output.mkdir(parents=True)
    generator = runpy.run_path(str(archive / "figures.py"), run_name="__main__")
    times = [row[2] for row in generator["timings"]()]
    assert times == sorted(times)
    agreement = json.loads((source / "agreement.json").read_text())["agreement_vs_m_mhw"]
    assert all(r["reference_events"] == 51533 for r in agreement.values())
    assert agreement["MATLAB detectc_cpu"]["exact_events"] == 51533
    charts = list(output.glob("*.svg"))
    assert len(charts) == 8
    for path in charts:
        assert path.read_text(encoding="utf-8") == (repo_root / "docs" / "figures" / path.name).read_text(encoding="utf-8")
        svg = ElementTree.parse(path).getroot()
        assert svg.get("lang") == ("zh-CN" if "-zh" in path.name else "en")
        labels = [e.text for e in svg.findall("{*}text")]
        assert "m_mhw detectc_cpu" in labels
        assert not any("MATLAB detectc" in label for label in labels)
        if "agreement" in path.name:
            assert labels[0] == ("海洋热浪检测一致性检查" if "-zh" in path.name else "Agreement in marine heatwave detection")
            for row in agreement.values():
                assert f'{row["reference_events"] - row["exact_events"]:,}' in labels
                assert f'{100 * row["exact_events"] / row["reference_events"]:.2f}%' in labels
                assert f'{100 * row["intersection_cell_days"] / row["union_cell_days"]:.4f}%' in labels
        else:
            assert labels[0] == ("海洋热浪检测性能测试" if "-zh" in path.name else "Marine heatwave detection benchmark")
            assert labels.count("marine-extremes") == 2
            single, double = ("单精度（默认）", "双精度") if "-zh" in path.name else ("Single (default)", "Double")
            assert labels.index(single) < labels.index(double)
            suffix = " s" if "mobile" in path.name else ""
            positions = [labels.index(f"{seconds:,.2f}{suffix}") for seconds in times]
            assert positions == sorted(positions)
            for value in ("14.93", "13.49", "8.88", "5.07"):
                assert any(label.split()[0] == value for label in labels)
            assert {"m_mhw detectc", "4,344,043", "4,344,899"} <= set(labels)
            assert "4,381,832" not in labels


def test_bench_oisst_global_exits_nonzero_on_failed_workloads(tmp_path: Path) -> None:
    import subprocess
    import sys

    script = Path(__file__).resolve().parents[2] / "benchmarks" / "bench_oisst_global.py"
    proc = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "missing.nc")],
        capture_output=True,
        text=True,
        check=False,
    )
    combined = proc.stdout + proc.stderr
    assert combined.count("FAILED:") == 5
    assert proc.returncode != 0
