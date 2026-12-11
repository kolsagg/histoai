"""``histoai eval ...``: programı araştırmacının elle ölçümleriyle karşılaştıran komutlar."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from histoai.cli_common import JsonOpt, agent_errors
from histoai.eval.points import TOLERANCE_UM

# --------------------------------------------------------------------------- eval
eval_app = typer.Typer(no_args_is_help=True, help="Compare the program with the researcher's manual measurements.")
ProjectArg = Annotated[Path, typer.Argument(help="Project folder")]


@eval_app.command("template")
def eval_template(path: ProjectArg = Path("."), json_out: JsonOpt = False) -> None:
    """Empty manual measurement table (05_manual/manual_measurements.csv: hayvan, kesit, ölçüm, değer,
    tekrar) and its column map (05_manual/columns.yaml). Existing files are never overwritten."""
    from histoai.agent import run_json
    from histoai.eval.project import write_template

    if json_out:
        run_json("eval template", lambda: write_template(path))
    out = write_template(path)
    for p in out["written"]:
        typer.echo(f"wrote {p}")
    if not out["written"]:
        typer.echo("Template files already exist; nothing written.")


@eval_app.command("compare")
def eval_compare(
    path: ProjectArg = Path("."),
    manual: Annotated[Path | None, typer.Option(help="Manual table (default: 05_manual/manual_measurements.csv)")] = None,
    column_map: Annotated[Path | None, typer.Option("--map", help="Column map (default: 05_manual/columns.yaml)")] = None,
    json_out: JsonOpt = False,
) -> None:
    """Program vs manual per measurement: bias, 95% limits of agreement (Bland-Altman), Lin CCC, percent
    error, n. Full per-section tables go to 05_manual/compare_sections.csv and compare_metrics.csv."""
    from histoai.agent import ExitCode, run_json
    from histoai.eval.project import compare_project

    def run():  # noqa: ANN202
        out = compare_project(path, manual, column_map)
        return out, None, ExitCode.OK if out["status"] == "ok" else ExitCode.GATE_FAILED

    if json_out:
        run_json("eval compare", run)
    with agent_errors():
        out, _, code = run()
    if out["scope"] == "tune":
        typer.echo("tuning animals only (test animals are left out)")
    for r in out["measurements"]:
        if "percent_error" not in r:
            typer.echo(f"{r['measurement']}: veri yetmiyor ({r['n_sections']} of {r['n_sections_eligible']} measured "
                       f"sections in the runs, {r['n_animals']} animals; needs all, >= {out['min_animals']} animals)")
            continue
        f = {k: "n/a" if v is None else f"{v:.4g}" for k, v in r.items() if isinstance(v, float | None)}
        typer.echo(f"{r['measurement']}: n={r['n_sections']} sections / {r['n_animals']} animals  bias={f['bias']}  "
                   f"LoA=[{f['loa_low']}, {f['loa_high']}]  CCC={f['ccc']}  r={f['pearson_r']}  "
                   f"error={f['percent_error']}%  ({r['direction']})")
    typer.echo(f"{out['manual_rows_unused']} manual rows unmatched; tables: {', '.join(map(str, out['tables']))}")
    raise typer.Exit(int(code))


@eval_app.command("split")
def eval_split(
    path: ProjectArg = Path("."),
    manual: Annotated[Path | None, typer.Option(help="Manual table (default: 05_manual/manual_measurements.csv)")] = None,
    column_map: Annotated[Path | None, typer.Option("--map", help="Column map (default: 05_manual/columns.yaml)")] = None,
    json_out: JsonOpt = False,
) -> None:
    """Freeze the animal-level tuning/test split (05_manual/split.json) of the manually measured animals.
    Created once; later calls never move an animal, new animals are added by a seeded hash."""
    from histoai.agent import run_json
    from histoai.eval.split import split_project

    if json_out:
        run_json("eval split", lambda: split_project(path, manual, column_map))
    with agent_errors():
        out = split_project(path, manual, column_map)
    typer.echo(f"split {out['state']}: {out['n_tune']} tuning / {out['n_test']} test animals "
               f"({out['n_added']} added, seed {out['seed']})")


@eval_app.command("gate")
def eval_gate(
    path: ProjectArg = Path("."),
    candidate: Annotated[Path, typer.Option(help="Analysis folder of the candidate (its sections.csv)")] = ...,
    current: Annotated[Path, typer.Option(help="Analysis folder of the current setting (its sections.csv)")] = ...,
    manual: Annotated[Path | None, typer.Option(help="Manual table (default: 05_manual/manual_measurements.csv)")] = None,
    column_map: Annotated[Path | None, typer.Option("--map", help="Column map (default: 05_manual/columns.yaml)")] = None,
    json_out: JsonOpt = False,
) -> None:
    """Gate: is the candidate better than the current result beyond noise on the frozen test animals?
    Paired bootstrap over animals; decision geçti (exit 0), kaldı or veri yetmiyor (exit 4)."""
    from histoai.agent import run_json
    from histoai.eval.gate import gate_exit_code, gate_project

    def run() -> tuple:
        from histoai.eval.project import analysis_dir

        analysis_dir(path, candidate, current)  # sahte koşu: yalnız 01_analysis altındaki koşular
        out = gate_project(path, candidate, current, manual, column_map)
        return out, None, gate_exit_code(out)

    if json_out:
        run_json("eval gate", run)
    with agent_errors():
        out, _, code = run()
    # serbest kapı ajana açık: hata ve güven aralığı yazılmaz (ayrıntı UI'daki eval raporunda)
    typer.echo(f"gate: {out['decision']} ({', '.join(out['reasons'])}); {out['n_test_animals']} test animals, "
               f"{out['n_sections_missing']} candidate sections missing")
    for r in out["measurements"]:
        typer.echo(f"  {r['measurement']}: {r['n_animals']} animals, {r['n_sections']} sections")
    old = out["old_sets"]
    typer.echo(f"old approved sets: {old['n_sets']} ({old['n_checked']} checked, {old['n_worse']} worse)")
    if out["more_animals"] is not None:
        typer.echo(f"need about {out['more_animals']} more animals (~{out['more_sections']} sections) measured by hand")
    raise typer.Exit(int(code))


@eval_app.command("points")
def eval_points(
    path: ProjectArg = Path("."),
    tolerance_um: Annotated[float, typer.Option(help="Match distance in micrometres")] = TOLERANCE_UM,
    json_out: JsonOpt = False,
) -> None:
    """Capillary point evaluation: the researcher's marked points (05_manual/capillary_points.csv: hayvan,
    kesit, x_um, y_um) vs the program's counted capillaries, one-to-one within a distance. Reports TP/FP/FN,
    F1 and count error; per-section table goes to 05_manual/points_sections.csv."""
    from histoai.agent import ExitCode, run_json
    from histoai.eval.points import points_project

    def run():  # noqa: ANN202
        out = points_project(path, tolerance_um)
        return out, None, ExitCode.OK if out["status"] == "ok" else ExitCode.GATE_FAILED

    if json_out:
        run_json("eval points", run)
    with agent_errors():
        out, _, code = run()
    if out["scope"] == "tune":
        typer.echo("tuning animals only (test animals are left out)")
    if out["status"] != "ok":
        typer.echo(f"points: veri yetmiyor ({out['n_sections_missing']} marked sections not in the runs, "
                   f"{out['n_animals']} animals; needs none missing, >= {out['min_animals']} animals); "
                   f"table: {out['tables'][0]}")
        raise typer.Exit(int(code))
    f1 = "n/a" if out["f1"] is None else f"{out['f1']:.3f}"
    typer.echo(f"points: {out['n_sections']} sections / {out['n_animals']} animals  TP={out['tp']} FP={out['fp']} "
               f"FN={out['fn']}  F1={f1}  count error={out['count_error_percent']:.3g}% ({out['direction']})  "
               f"{out['n_sections_missing']} sections not in the runs; table: {out['tables'][0]}")


@eval_app.command("suggest")
def eval_suggest(
    path: ProjectArg = Path("."),
    n: Annotated[int, typer.Option(help="How many sections to suggest")] = 10,
    json_out: JsonOpt = False,
) -> None:
    """Sections most worth measuring by hand: ~70% that look wrong (failed, empty, outlier), ~30% random
    (fixed seed), never already measured, tuning animals only once the split exists. Agent output has
    anonymous codes (kesit-NN); real names are in 05_manual/suggested_sections.csv."""
    from histoai.agent import run_json
    from histoai.eval.suggest import suggest_project

    if json_out:
        run_json("eval suggest", lambda: suggest_project(path, n))
    with agent_errors():
        out = suggest_project(path, n)
    typer.echo(f"suggested {out['n_suggested']} sections ({out['n_looks_wrong']} look wrong, {out['n_random']} random, "
               f"scope {out['scope']}); list with real names: {out['tables'][0]}")
