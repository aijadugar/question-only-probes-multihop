"""Paper assets in demo mode: formulas, diagrams, figures, tables, values, bundle."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from qprobe import diagrams, formulas, values
from qprobe.paper import (
    DEMO_WATERMARK,
    MAIN_TEX_TEMPLATE,
    build_assets,
    write_demo_results,
)


def test_demo_build_generates_every_asset(tmp_path):
    repo = tmp_path
    (repo / "docs").mkdir()
    (repo / "README.md").write_text("# readme\n", encoding="utf-8")
    outputs = build_assets(demo=True, repo_root=repo, bundle=True, compile_paper=False)

    assets = repo / "paper_assets_demo"
    assert (assets / "formulas.tex").exists()
    assert (assets / "values.tex").exists()
    assert (assets / "values.json").exists()
    assert (assets / "tables" / "auroc.tex").exists()
    assert (assets / "tables" / "auroc.csv").exists()
    assert (assets / "tables" / "cost.tex").exists()
    assert (assets / "tables" / "transfer_gap.tex").exists()
    assert list((assets / "figures").glob("*.png"))
    assert list((assets / "figures").glob("*.pdf"))
    assert (repo / "paper_assets_demo.zip").exists()
    assert (assets / "main.tex").exists()
    assert outputs["compile"]["status"] == "skipped"


def test_bundle_is_one_self_contained_folder(tmp_path):
    """main.tex + references.bib + formulas/values + tables/figures/diagrams."""
    (tmp_path / "paper").mkdir()
    (tmp_path / "paper" / "references.bib").write_text(
        "@article{ref, title={T}, year={2024}}\n", encoding="utf-8"
    )
    (tmp_path / "docs").mkdir()
    outputs = build_assets(demo=True, repo_root=tmp_path, bundle=True, compile_paper=False)
    bundle = tmp_path / "paper_assets_demo"

    for name in ("main.tex", "references.bib", "formulas.tex", "values.tex"):
        assert (bundle / name).exists(), name
    assert (bundle / "tables" / "auroc.tex").exists()
    assert list((bundle / "figures").glob("*.pdf"))
    assert list((bundle / "diagrams").glob("*.pdf"))

    text = (bundle / "main.tex").read_text(encoding="utf-8")
    assert r"\input{values}" in text
    assert r"\graphicspath{{figures/}{diagrams/}}" in text
    # formulas live in Method, after the section heading
    assert text.index(r"\input{formulas}") > text.index(r"\section{Method}")
    assert r"\input{tables/auroc}" in text
    # every path is relative to the bundle root
    assert "paper_assets" not in text
    assert outputs["main_tex"] == str(bundle / "main.tex")

    with zipfile.ZipFile(tmp_path / "paper_assets_demo.zip") as archive:
        names = set(archive.namelist())
    assert "paper_assets_demo/main.tex" in names
    assert "paper_assets_demo/references.bib" in names
    assert "paper_assets_demo/tables/auroc.tex" in names
    assert "paper_assets_demo/formulas.tex" in names


def test_every_input_and_graphics_target_exists_in_the_bundle(tmp_path):
    """The bundle is self-contained: no \\input or \\includegraphics dangles."""
    (tmp_path / "docs").mkdir()
    build_assets(demo=True, repo_root=tmp_path, bundle=False, compile_paper=False)
    bundle = tmp_path / "paper_assets_demo"
    text = (bundle / "main.tex").read_text(encoding="utf-8")

    for ref in re.findall(r"\\input\{([^}]+)\}", text):
        assert (bundle / f"{ref}.tex").exists(), ref
    for name in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
        assert (bundle / "figures" / name).exists(), name
    assert r"\bibliography{references}" in text
    assert (bundle / "references.bib").exists()


def test_committed_paper_skeleton_matches_the_generated_template(repo_root):
    """paper/main.tex must stay identical to the bundle template."""
    committed = (repo_root / "paper" / "main.tex").read_text(encoding="utf-8")
    assert committed == MAIN_TEX_TEMPLATE


def test_diagrams_are_byte_identical_across_processes(tmp_path):
    """Deterministic across interpreters too: no wall-clock metadata may leak."""
    repo_root = Path(__file__).resolve().parents[1]
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "from qprobe import diagrams; diagrams.write_diagrams(sys.argv[2])"
    )
    outputs = []
    for run in ("a", "b"):
        target = tmp_path / run
        subprocess.run(
            [sys.executable, "-c", code, str(repo_root / "src"), str(target)],
            check=True,
            capture_output=True,
            text=True,
        )
        outputs.append(target)
    for name in ("pipeline", "tokenpos", "experiment"):
        for suffix in (".svg", ".pdf", ".png"):
            left = (outputs[0] / "diagrams" / f"{name}{suffix}").read_bytes()
            right = (outputs[1] / "diagrams" / f"{name}{suffix}").read_bytes()
            assert left == right, f"{name}{suffix} differs across processes"


def test_demo_is_loudly_labelled(tmp_path):
    build_assets(demo=True, repo_root=tmp_path, bundle=False, compile_paper=False)
    values_tex = (tmp_path / "paper_assets_demo" / "values.tex").read_text(encoding="utf-8")
    assert r"\providecommand{\DemoMode}{1}" in values_tex
    assert DEMO_WATERMARK in (tmp_path / "paper_assets_demo" / "README_UPLOAD.txt").read_text(
        encoding="utf-8"
    )
    assert DEMO_WATERMARK in (tmp_path / "results_demo" / "SYNTHETIC_NOTICE.txt").read_text(
        encoding="utf-8"
    )


def test_demo_never_touches_the_real_results_or_readme(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("# untouched\n", encoding="utf-8")
    build_assets(demo=True, repo_root=tmp_path, bundle=False, compile_paper=False)
    assert readme.read_text(encoding="utf-8") == "# untouched\n"
    assert not (tmp_path / "results").exists()
    assert not (tmp_path / "paper_assets").exists()


def test_real_mode_refuses_when_results_are_missing(tmp_path):
    with pytest.raises(FileNotFoundError) as excinfo:
        build_assets(demo=False, repo_root=tmp_path, bundle=False, compile_paper=False)
    message = str(excinfo.value)
    assert "Missing files" in message
    assert "triviaqa.json" in message and "metrics" in message


def test_macro_names_are_letters_only_and_unique():
    keys = [
        "auroc_tbg_probe_hotpotqa",
        "auroc_slt_probe_2wikimultihop",
        "n_questions_musique",
        "auroc_hops_2_tbg_probe",
        "cost_sec_per_q_ptrue_musique",
        "ci_includes_chance_ptrue_musique",
    ]
    mapping = values.check_macro_uniqueness(keys)
    for macro in mapping.values():
        assert macro.isalpha(), macro
        assert macro.startswith("Val")
    assert len(set(mapping.values())) == len(keys)


def test_macro_name_spells_out_digits():
    assert values.macro_name("auroc_hops_2_tbg") == "ValAurocHopsTwoTbg"
    assert values.macro_name("layer_27") == "ValLayerTwoSeven"


def test_macro_collision_raises():
    with pytest.raises(ValueError, match="collision"):
        values.check_macro_uniqueness(["a_2", "a_two"])


def test_values_tex_skips_non_finite():
    text = values.render_values_tex({"good": 0.5, "bad": float("nan")}, demo=False)
    assert r"\newcommand{\ValGood}{0.500}" in text
    assert "bad" not in text.lower()


def test_readme_block_has_markers_and_no_results_placeholder():
    block = values.render_readme_block({})
    assert block.startswith(values.RESULTS_START)
    assert block.endswith(values.RESULTS_END)
    assert "No results yet" in block


def test_update_readme_replaces_only_between_markers(tmp_path):
    path = tmp_path / "README.md"
    path.write_text(
        f"intro\n{values.RESULTS_START}\nold\n{values.RESULTS_END}\noutro\n", encoding="utf-8"
    )
    values.update_readme(path, f"{values.RESULTS_START}\nnew\n{values.RESULTS_END}")
    text = path.read_text(encoding="utf-8")
    assert "intro" in text and "outro" in text
    assert "old" not in text
    assert "new" in text


def test_demo_values_are_read_from_demo_files(tmp_path):
    build_assets(demo=True, repo_root=tmp_path, bundle=False, compile_paper=False)
    payload = json.loads(
        (tmp_path / "paper_assets_demo" / "values.json").read_text(encoding="utf-8")
    )
    assert payload["n_questions_hotpotqa"] == 200
    assert 0.5 <= payload["auroc_tbg_probe_hotpotqa"] <= 1.0
    assert all(isinstance(k, str) for k in payload)


def test_diagrams_are_byte_identical_on_rerun(tmp_path):
    first = tmp_path / "a"
    second = tmp_path / "b"
    diagrams.write_diagrams(first)
    diagrams.write_diagrams(second)
    for name in ("pipeline", "tokenpos", "experiment"):
        for suffix in (".svg", ".pdf", ".png"):
            left = (first / "diagrams" / f"{name}{suffix}").read_bytes()
            right = (second / "diagrams" / f"{name}{suffix}").read_bytes()
            assert left == right, f"{name}{suffix} is not deterministic"


def test_formula_registry_is_shared_between_tex_and_markdown(tmp_path):
    outputs = formulas.write_formulas(tmp_path / "assets", tmp_path / "docs")
    tex = outputs["tex"].read_text(encoding="utf-8")
    md = outputs["markdown"].read_text(encoding="utf-8")
    for formula in formulas.FORMULAS.values():
        assert formula.latex in tex
        assert formula.latex in md


def test_demo_results_use_the_real_layout(tmp_path):
    demo = write_demo_results(tmp_path / "results_demo")
    for dataset in ("triviaqa", "hotpotqa", "twikimultihop", "musique"):
        assert (demo / "metrics" / f"{dataset}.json").exists()
        assert (demo / "probes" / f"{dataset}.json").exists()
    payload = json.loads((demo / "metrics" / "musique.json").read_text(encoding="utf-8"))
    assert payload["auroc_by_hops"], "MuSiQue demo must carry hop breakdowns"


def test_pipeline_figures_stage_renders_from_a_results_tree(tmp_path):
    """The pipeline's figures stage reads a results layout, not live model state."""
    from qprobe.paper import write_demo_results
    from qprobe.pipeline import build_context, run_stage

    results = write_demo_results(tmp_path / "results_demo")
    ctx = build_context(results_dir=results, datasets=("triviaqa",))
    run_stage(ctx, "figures")
    for name in ("auroc_bars", "auroc_by_layer", "transfer_gap", "selective_accuracy",
                 "reliability", "cost_vs_auroc", "accuracy_by_dataset"):
        assert (results / "figures" / f"{name}.png").exists(), name
        assert (results / "figures" / f"{name}.pdf").exists(), name
