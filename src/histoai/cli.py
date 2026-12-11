"""Command-line interface: ``histoai inspect | convert | analyze | aggregate | export-results | fixtures | sheet | device``."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Annotated

import dask
import typer
from typer.core import TyperGroup

from histoai.core.device import select_device
from histoai.core.provenance import RunRecord
from histoai.core.settings import Settings
from histoai.io import ChannelMapper, SeriesInfo, open_image
from histoai.io.export import write_ome_zarr
from histoai.qc import save_thumbnail


class _AgentGroup(TyperGroup):
    """``--json`` kipinde argüman hataları da zarf olur, stderr boş kalır (histoai.agent.json_mode)."""

    def main(self, args=None, prog_name=None, complete_var=None, standalone_mode=True, **extra):
        argv = list(sys.argv[1:] if args is None else args)
        if "--json" not in argv:
            return super().main(args, prog_name, complete_var, standalone_mode, **extra)
        from histoai.agent.json_mode import json_main

        command = argv[0] if argv and argv[0] in self.commands else "unknown"  # ajana yalnız kayıtlı komut adı
        json_main(lambda: super(_AgentGroup, self).main(argv, prog_name, complete_var, False, **extra), command)


app = typer.Typer(add_completion=False, no_args_is_help=True, cls=_AgentGroup,
                  help="HistoAI: reproducible histology quantification.")
sheet_app = typer.Typer(no_args_is_help=True, help="Sample sheet tools.")
app.add_typer(sheet_app, name="sheet")
from histoai.hitl.cli import hitl_app  # noqa: E402

app.add_typer(hitl_app, name="hitl")

log = logging.getLogger("histoai")

SettingsOpt = Annotated[Path | None, typer.Option("--settings", help="Settings YAML.")]
ReaderOpt = Annotated[str, typer.Option(help="auto | bioio-lif | readlif | ometiff")]
ChannelOrderOpt = Annotated[
    str | None, typer.Option(help="Channel names in acquisition order, e.g. WGA,IB4,DAPI")
]
PixelOpt = Annotated[
    float | None, typer.Option(help="Override µm/px (recorded as user_override). Avoid.")
]


def _setup(verbose: bool, settings_path: Path | None) -> Settings:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    settings = Settings.load(settings_path)
    if settings.cache_dir:
        settings.cache_dir.mkdir(parents=True, exist_ok=True)
        dask.config.set({"temporary-directory": str(settings.cache_dir)})
    return settings


def _split(v: str | None) -> list[str] | None:
    return [c.strip() for c in re.split(r"[,;|]", v) if c.strip()] if v else None


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name.replace("/", "__")).strip("_") or "series"


def _describe(info: SeriesInfo) -> str:
    c, z, y, x = info.shape_czyx
    hy, hx = info.physical_extent_mm
    chans = ", ".join(f"{ch.index}:{ch.raw_name}->{ch.name}[{ch.matched_by}]" for ch in info.channels)
    mosaic = f" mosaic({info.n_tiles} tiles)" if info.is_mosaic else ""
    return (f"[{info.index}] {info.name}\n"
            f"    shape CZYX={c}x{z}x{y}x{x} {info.dtype}{' RGB' if info.is_rgb else ''}{mosaic}"
            f"  ({info.nbytes / 1e9:.2f} GB)\n"
            f"    pixel {info.pixel_size.x_um:.4f} x {info.pixel_size.y_um:.4f} µm "
            f"({info.pixel_size.source})  extent {hy:.2f} x {hx:.2f} mm\n"
            f"    channels {chans}")


# --------------------------------------------------------------------------- inspect
@app.command()
def inspect(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help=".lif / .ome.tif")],
    reader: ReaderOpt = "auto",
    channel_order: ChannelOrderOpt = None,
    pixel_size_um: PixelOpt = None,
    out: Annotated[Path | None, typer.Option(
        help="If set, write series JSON, QC thumbnails and a run record here.")] = None,
    dump_xml: Annotated[bool, typer.Option(help="Also save raw file metadata (XML) to --out.")] = False,
    thumb_px: int = 1024,
    settings_path: SettingsOpt = None,
    verbose: Annotated[bool, typer.Option("-v")] = False,
) -> None:
    """List series, dimensions, calibration and channel mapping. Reads metadata only
    (plus a strided preview when --out is given)."""
    settings = _setup(verbose, settings_path)
    mapper = ChannelMapper.from_yaml(settings.channels_config)
    with open_image(path, reader=reader if reader != "auto" else settings.reader,
                    channel_mapper=mapper, channel_order=_split(channel_order),
                    pixel_size_override_um=pixel_size_um) as r:
        infos = r.series()
        typer.echo(f"{path.name}: {len(infos)} series via '{r.name}'")
        for note in r.notes:
            typer.echo(f"  note: {note}")
        for info in infos:
            typer.echo(_describe(info))
        if out is None:
            return
        out.mkdir(parents=True, exist_ok=True)
        rec = RunRecord(command="inspect", parameters={
            "reader": r.name, "channel_order": _split(channel_order),
            "pixel_size_override_um": pixel_size_um, "thumb_px": thumb_px})
        rec.add_input(path)
        rec.notes += r.notes
        series_json = out / f"{_safe(path.stem)}.series.json"
        series_json.write_text(json.dumps([i.model_dump(mode="json") for i in infos], indent=2))
        rec.outputs.append(str(series_json))
        for info in infos:
            png = out / f"{_safe(path.stem)}__{_safe(info.name)}.qc.png"
            save_thumbnail(r.get_dask(info.index), info, png, max_px=thumb_px)
            rec.outputs.append(str(png))
        if dump_xml and (xml := r.raw_metadata()):
            xml_path = out / f"{_safe(path.stem)}.metadata.xml"
            xml_path.write_text(xml)
            rec.outputs.append(str(xml_path))
        typer.echo(f"wrote {rec.write(out)}")


# --------------------------------------------------------------------------- convert
@app.command()
def convert(
    source: Annotated[Path, typer.Argument(exists=True, dir_okay=False,
                                           help="Image file, or a sample sheet (.csv/.yaml)")],
    out: Annotated[Path | None, typer.Option(
        help="Output dir (else HISTOAI_OUTPUT_DIR / settings). Put it on an external drive.")] = None,
    series: Annotated[list[str] | None, typer.Option(
        help="Series name or index (repeatable). Default: all.")] = None,
    reader: ReaderOpt = "auto",
    channel_order: ChannelOrderOpt = None,
    pixel_size_um: PixelOpt = None,
    levels: Annotated[int | None, typer.Option(help="Pyramid levels")] = None,
    chunk: Annotated[int | None, typer.Option(help="Chunk edge in px")] = None,
    min_free_gb: Annotated[float | None, typer.Option(help="Keep this much disk free")] = None,
    workers: Annotated[int, typer.Option(help="dask threads (memory ~ workers x chunk)")] = 4,
    overwrite: bool = False,
    settings_path: SettingsOpt = None,
    verbose: Annotated[bool, typer.Option("-v")] = False,
) -> None:
    """Export series to OME-Zarr (optional step: analysis can also read .lif directly).
    Writes a QC thumbnail per series and a run record."""
    settings = _setup(verbose, settings_path)
    try:
        out_dir = settings.resolve_output_dir(out)
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from e
    ex = settings.export
    levels = levels or ex.pyramid_levels
    chunk = chunk or ex.chunk_yx
    min_free = ex.min_free_gb if min_free_gb is None else min_free_gb
    mapper = ChannelMapper.from_yaml(settings.channels_config)

    # Build the job list: (file, series selector, channel_order, px override, output stem)
    jobs: list[tuple[Path, str | int | None, list[str] | None, float | None, Path]] = []
    if source.suffix.lower() in {".csv", ".tsv", ".yaml", ".yml"}:
        from histoai.metadata import SampleSheet

        sheet = SampleSheet.load(source)
        if missing := sheet.missing_files():
            typer.echo(f"Missing files: {[str(m) for m in missing]}", err=True)
            raise typer.Exit(2)
        for s in sheet.samples:
            stem = out_dir / _safe(s.animal_id) / f"{s.organ}_{s.stain}_{_safe(s.section_id)}"
            jobs.append((s.file, s.series_selector, s.channel_order, s.pixel_size_um, stem))
    else:
        with open_image(source, reader=reader, channel_mapper=mapper) as r:
            names = [str(x) for x in series] if series else [str(i.index) for i in r.series()]
        for sel in names:
            jobs.append((source, sel, _split(channel_order), pixel_size_um,
                         out_dir / _safe(source.stem)))

    rec = RunRecord(command="convert", parameters={
        "source": str(source), "levels": levels, "chunk": chunk, "min_free_gb": min_free,
        "workers": workers, "reader": reader, "device": select_device(settings.device).name,
    })
    with dask.config.set(scheduler="threads", num_workers=workers):
        for file, sel, order, px, stem in jobs:
            with open_image(file, reader=reader, channel_mapper=mapper, channel_order=order,
                            pixel_size_override_um=px) as r:
                info = r.get_series(sel)
                arr = r.get_dask(sel)
                base = stem if source.suffix.lower() in {".csv", ".tsv", ".yaml", ".yml"} \
                    else stem / _safe(info.name)
                base.parent.mkdir(parents=True, exist_ok=True)
                zpath = base.with_name(base.name + ".ome.zarr")
                typer.echo(f"{file.name}::{info.name} -> {zpath}")
                write_ome_zarr(arr, info, zpath, levels=levels, chunk_yx=chunk,
                               overwrite=overwrite, min_free_gb=min_free)
                png = save_thumbnail(arr, info, base.with_name(base.name + ".qc.png"))
                rec.add_input(file)
                rec.notes += [f"{file.name}::{info.name}: {n}" for n in r.notes]
                rec.outputs += [str(zpath), str(png)]
    typer.echo(f"wrote {rec.write(out_dir / '_runs')}")


# --------------------------------------------------------------------------- analyze
REPORT_KEYS = {
    "wga_ib4": ("n_cm_accepted", "csa_um2_mean", "capillary_density_per_mm2", "capillary_to_cm_ratio"),
    "sirius_red": ("tissue_area_mm2", "fibrosis_pct", "interstitial_fibrosis_pct", "perivascular_fibrosis_pct"),
    "laminin_csa": ("n_fiber_accepted", "fiber_csa_um2_mean", "fiber_density_per_mm2"),
    "adipocyte_area": ("n_adipocyte_accepted", "adipocyte_area_um2_mean", "adipocyte_density_per_mm2"),
}


@app.command()
def analyze(
    sheet: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Sample sheet")],
    stain: Annotated[str, typer.Option(help="Plugin key (see `histoai plugins`), or `all` = every stain in "
                                       "the sheet into <out>/<stain>/")] = "wga_ib4",
    out: Annotated[Path | None, typer.Option(help="Output dir (else HISTOAI_OUTPUT_DIR / settings)")] = None,
    params: Annotated[Path | None, typer.Option(help="Plugin parameter YAML/JSON (partial is fine); with "
                                                "--stain all a mapping stain -> parameters")] = None,
    backend: Annotated[str | None, typer.Option(help="Override segmentation backend: classical | cellpose")] = None,
    model: Annotated[str | None, typer.Option(
        help="Cellpose model: registry ref (wga_ib4/heart/v002, .../latest), built-in name or weights file. "
        "Implies --backend cellpose")] = None,
    models_dir: Annotated[Path | None, typer.Option(help="Model registry root (else HISTOAI_MODELS_DIR, ./models)")] = None,
    animal: Annotated[list[str] | None, typer.Option(help="Only these animal IDs (repeatable)")] = None,
    reader: ReaderOpt = "auto",
    workers: Annotated[int, typer.Option(help="dask threads for reading")] = 4,
    settings_path: SettingsOpt = None,
    verbose: Annotated[bool, typer.Option("-v")] = False,
    live: Annotated[bool, typer.Option(help="Write <out>/live_progress.png + .json while each section runs "
                                       "(finished tiles painted green, empty background grey)")] = True,
    live_every: Annotated[int | None, typer.Option(help="Refresh the live preview every N tiles "
                                                   "(default 5 on MPS/CUDA, 1 on CPU)")] = None,
) -> None:
    """Run a stain plugin on every matching section of a sample sheet. Writes per-section
    tables (CSV + Parquet), QC overlays, a section table and parameter/run snapshots."""
    import yaml

    from histoai.core.engine import analyze_sheet
    from histoai.metadata import SampleSheet

    settings = _setup(verbose, settings_path)
    try:
        out_dir = settings.resolve_output_dir(out)
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from e
    p: dict = yaml.safe_load(params.read_text()) if params else {}
    p = p or {}
    if stain == "all":  # every stain in the sheet -> <out>/<stain>/; params YAML maps stain -> params
        import tempfile

        stains = sorted({x.stain for x in SampleSheet.load(sheet).samples})
        for st in stains:
            sub = p.get(st)
            with tempfile.TemporaryDirectory() as tmp:
                pf = None
                if sub:
                    pf = Path(tmp) / "p.yaml"
                    pf.write_text(yaml.safe_dump(sub))
                typer.echo(f"== {st}")
                analyze(sheet, st, out_dir / st, pf, backend if st == "wga_ib4" else None,
                        model if st == "wga_ib4" else None, models_dir, animal, reader, workers, settings_path, verbose,
                        live, live_every)
        typer.echo(f"next: histoai aggregate {' '.join(str(out_dir / st) for st in stains)} --out {out_dir / 'aggregate'}")
        return
    from histoai.agent.contract import AgentError
    from histoai.proposals.defaults import project_defaults
    from histoai.ui.core import merge

    try:  # proje varsayılanları (kapıdan geçen öneriler, numune listesinin klasöründe) --params'ın altında
        p = merge(project_defaults(sheet.parent, stain), p)
    except AgentError as e:
        typer.echo(f"{e.message} {e.suggestion}", err=True)
        raise typer.Exit(2) from e
    if backend:
        p.setdefault("segmentation", {})["backend"] = backend
    from histoai.plugins import get_plugin

    fields = get_plugin(stain).Params.model_fields
    if (backend or model) and "segmentation" not in fields:
        typer.echo(f"--backend/--model do not apply to the {stain} plugin", err=True)
        raise typer.Exit(2)
    if model:
        from histoai.hitl.registry import ENV_MODELS_DIR, ModelRegistry, is_registry_ref

        if models_dir:
            os.environ[ENV_MODELS_DIR] = str(models_dir)
        if is_registry_ref(model):
            try:
                model = "registry:" + ModelRegistry().resolve(model).ref  # pin "latest" in the snapshot
            except (KeyError, ValueError) as e:
                typer.echo(str(e), err=True)
                raise typer.Exit(2) from e
        p.setdefault("segmentation", {}).update({"backend": "cellpose", "cellpose_model": model})
    if settings.device != "auto" and "device" in fields:
        p.setdefault("device", settings.device)
    s = SampleSheet.load(sheet)
    if missing := s.missing_files():
        typer.echo(f"Missing files: {[str(m) for m in missing]}", err=True)
        raise typer.Exit(2)

    def report(sample, summ) -> None:  # noqa: ANN001
        keys = REPORT_KEYS.get(stain, ())
        vals = "  ".join(f"{k}={summ.get(k, float('nan')):.3g}" for k in keys)
        typer.echo(f"{sample.animal_id}/{sample.section_id}: {vals}  ({summ['runtime_s']}s)")

    if live:
        typer.echo(f"live preview: {out_dir / 'live_progress.png'} (status: live_progress.json)")
    with dask.config.set(scheduler="threads", num_workers=workers):
        sections = analyze_sheet(s, stain, out_dir, params=p, reader=reader,
                                 channel_mapper=ChannelMapper.from_yaml(settings.channels_config),
                                 animals=animal, on_section=report, live=live, live_every=live_every)
    typer.echo(f"{len(sections)} sections -> {out_dir / 'sections.csv'}")


@app.command()
def aggregate(
    runs: Annotated[list[Path], typer.Argument(exists=True, help="`histoai analyze` output dirs (any stains/organs)")],
    out: Annotated[Path, typer.Option(help="Output dir for animal-level tables, Prism CSVs, correlations")],
    group_order: Annotated[str | None, typer.Option(
        help="Prism column order, e.g. Chow_WT,HFpEF_WT,HFpEF_MusclinKO (default: controls and WT first)")] = None,
    reference_organ: Annotated[str, typer.Option(help="Correlate this organ's readouts against all others")] = "heart",
    min_animals: Annotated[int, typer.Option(help="Minimum animals for a correlation")] = 5,
    correlate_by: Annotated[str, typer.Option(help="Also correlate within strata of this column ('' = off)")] = "condition",
    feature: Annotated[list[str] | None, typer.Option(help="Extra readouts <organ>.<stain>.<metric> (repeatable)")] = None,
) -> None:
    """Animal-level master table across organs and stains (no pseudoreplication), GraphPad
    Prism column tables per readout, and the inter-organ correlation summary."""
    from histoai.aggregate.master import aggregate_runs

    r = aggregate_runs(runs, out, group_order=group_order.split(",") if group_order else None,
                       reference_organ=reference_organ, min_animals=min_animals,
                       correlate_by=correlate_by or None, extra_features=feature or ())
    typer.echo(f"{r['n_animals']} animals, {r['n_sections']} sections, {len(r['readouts'])} readouts -> {out}")
    typer.echo(f"groups (Prism column order): {', '.join(r['groups'])}")
    c = r["correlations"]
    if c is not None:
        top = c[c.stratum == "all"].dropna(subset=["spearman_rho"])
        top = top.reindex(top.spearman_rho.abs().sort_values(ascending=False).index).head(6)
        for _, x in top.iterrows():
            typer.echo(f"  {x.label_ref} ~ {x.label_other}: rho {x.spearman_rho:+.2f} (q {x.spearman_q_bh:.3f}, n {x.n_animals})")


@app.command("export-results")
def export_results_cmd(
    analysis: Annotated[Path, typer.Argument(exists=True, file_okay=False,
                                             help="Analysis folder (runs with sections.csv at or below it)")],
    out: Annotated[Path, typer.Option(help="Results folder, e.g. <project>/04_results")],
    group_order: Annotated[str | None, typer.Option(help="Prism column order, e.g. Chow_WT,HFpEF_WT")] = None,
    reference_organ: Annotated[str, typer.Option(help="Correlate this organ's readouts against all others")] = "heart",
    min_animals: Annotated[int, typer.Option(help="Minimum animals for a correlation")] = 5,
    correlate_by: Annotated[str, typer.Option(help="Also correlate within strata of this column ('' = off)")] = "condition",
) -> None:
    """Clean deliverables: summary_by_animal.csv, qc_images/, prism_tables/ (internal tables,
    manifest.csv and export.json go to <out>/.internal/)."""
    from histoai.aggregate.export import export_results, find_analysis_runs

    runs = find_analysis_runs(analysis)
    if not runs:
        typer.echo(f"No analysis runs (sections.csv) found in {analysis}", err=True)
        raise typer.Exit(2)
    r = export_results(runs, out, group_order=group_order.split(",") if group_order else None,
                       reference_organ=reference_organ, min_animals=min_animals, correlate_by=correlate_by or None)
    typer.echo(f"{r['n_animals']} animals, {r['n_sections']} sections from {len(runs)} run(s) -> {out}")
    typer.echo(f"  {r['summary']} · {r['n_prism_tables']} Prism tables · {r['n_qc_images']} QC images")


@app.command()
def plugins() -> None:
    """List registered stain plugins."""
    from histoai.plugins import available_plugins

    for key, cls in sorted(available_plugins().items()):
        organs = ",".join(str(o) for o in cls.supported_organs)
        typer.echo(f"{key:12s} {cls.description}  [channels: {', '.join(cls.required_channels)}"
                   f"{' + optional ' + ', '.join(cls.optional_channels) if cls.optional_channels else ''};"
                   f" organs: {organs}]")


# --------------------------------------------------------------------------- fixtures
@app.command()
def fixtures(
    out: Annotated[Path, typer.Argument(help="Directory for the synthetic study")],
    stain: Annotated[str, typer.Option(help="wga_ib4 | sirius_red | laminin_csa (quad) | adipocyte_area (adipose) | "
                                       "multiorgan (same animals in heart, quad, eWAT; sizes fixed)")] = "wga_ib4",
    animals_per_group: int = 3,
    sections: Annotated[int, typer.Option(help="Sections per animal")] = 2,
    size: Annotated[int, typer.Option(help="Section edge in px")] = 2048,
    pixel_size_um: float = 0.5,
    dapi: Annotated[bool, typer.Option(help="wga_ib4 only")] = True,
    lut_names: Annotated[bool, typer.Option(
        help="wga_ib4 only: name channels Green/Red/Gray like LAS X often does")] = False,
    bit_depth: Annotated[int, typer.Option(help="wga_ib4 only: 12 or 16")] = 16,
    counterstain: Annotated[str, typer.Option(help="sirius_red only: picric | fast_green")] = "picric",
    batch_strength: Annotated[float, typer.Option(
        help="sirius_red only: slide-to-slide colour/intensity variation (0 = none)")] = 1.0,
    seed: int = 0,
) -> None:
    """Generate a synthetic study with ground truth + a sample sheet: WGA/IB4 or Sirius Red
    heart, laminin quad, H&E adipose, or a multi-organ study (multiorgan) for aggregation."""
    params: dict = {"stain": stain, "animals_per_group": animals_per_group, "sections": sections,
                    "size": size, "pixel_size_um": pixel_size_um, "seed": seed}
    if stain == "wga_ib4":
        from histoai.fixtures import SectionParams, write_fixture_set

        base = SectionParams(height_px=size, width_px=size, pixel_size_um=pixel_size_um,
                             include_dapi=dapi, bit_depth=bit_depth)
        sheet = write_fixture_set(out, animals_per_group=animals_per_group,
                                  sections_per_animal=sections, base=base,
                                  channel_naming="lut" if lut_names else "target", seed=seed)
        params |= {"dapi": dapi, "lut_names": lut_names, "bit_depth": bit_depth}
    elif stain == "sirius_red":
        from histoai.fixtures.sirius_red import SiriusParams, write_sirius_fixture_set

        sp = SiriusParams(height_px=size, width_px=size, pixel_size_um=pixel_size_um, counterstain=counterstain)
        sheet = write_sirius_fixture_set(out, animals_per_group=animals_per_group, sections_per_animal=sections,
                                         base=sp, batch_strength=batch_strength, seed=seed)
        params |= {"counterstain": counterstain, "batch_strength": batch_strength}
    elif stain in {"laminin_csa", "adipocyte_area"}:
        from histoai.fixtures.membrane_tissue import write_mosaic_fixture_set

        sheet = write_mosaic_fixture_set(out, kind="quad" if stain == "laminin_csa" else "adipose",
                                         animals_per_group=animals_per_group, sections_per_animal=sections,
                                         size=size, seed=seed)
    elif stain == "multiorgan":
        from histoai.fixtures.multiorgan import write_multiorgan_study

        sheet = write_multiorgan_study(out, animals_per_group=animals_per_group, sections_per_organ=sections, seed=seed)
    else:
        typer.echo(f"No fixture generator for stain {stain!r} "
                   "(wga_ib4 | sirius_red | laminin_csa | adipocyte_area | multiorgan)", err=True)
        raise typer.Exit(2)
    rec = RunRecord(command="fixtures", parameters=params)
    rec.outputs.append(str(sheet))
    rec.write(out / "_runs")
    typer.echo(f"Synthetic study written to {out} (sample sheet: {sheet})")


@app.command("stain-reference")
def stain_reference(
    image: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Well-stained PSR section")],
    out: Annotated[Path, typer.Option(help="Reference YAML to write")] = Path("sirius_reference.yaml"),
    series: Annotated[str | None, typer.Option(help="Series name or index")] = None,
    params: Annotated[Path | None, typer.Option(help="sirius_red parameter YAML")] = None,
    organ: str = "heart",
    reader: ReaderOpt = "auto",
    verbose: Annotated[bool, typer.Option("-v")] = False,
) -> None:
    """Build a Sirius Red stain-normalisation reference (stain vectors + collagen level) from
    one well-stained section. Use it with ``normalization: {reference: <yaml>}``."""
    import yaml

    from histoai.metadata import SampleRecord
    from histoai.plugins.sirius_red import SiriusRedParams, build_reference

    _setup(verbose, None)
    p = SiriusRedParams.model_validate(yaml.safe_load(params.read_text()) or {}) if params else None
    sample = SampleRecord(animal_id="reference", genotype="na", condition="na", organ=organ,
                          stain="sirius_red", section_id="reference", file=image, series=series)
    with open_image(image, reader=reader) as r:
        info = r.get_series(sample.series_selector)
        ref = build_reference(r.get_dask(sample.series_selector), info, sample,
                              out.parent / f"{out.stem}_qc", params=p)
    out.write_text(yaml.safe_dump(ref, sort_keys=False))
    typer.echo(f"Reference written to {out}: collagen level {ref['reference_level']}, "
               f"sirius vector {ref['sirius_vector']}")


# --------------------------------------------------------------------------- sheet / device
@sheet_app.command("validate")
def sheet_validate(sheet: Annotated[Path, typer.Argument(exists=True, dir_okay=False)]) -> None:
    """Validate a sample sheet and print the animal-level design table."""
    from histoai.metadata import SampleSheet

    try:
        s = SampleSheet.load(sheet)
    except Exception as e:  # noqa: BLE001 - show validation errors verbatim
        typer.echo(f"INVALID: {e}", err=True)
        raise typer.Exit(1) from e
    typer.echo(f"{len(s.samples)} sections from {s.to_frame().animal_id.nunique()} animals")
    typer.echo(s.animals().to_string(index=False))
    if missing := s.missing_files():
        typer.echo(f"WARNING missing files: {[str(m) for m in missing]}", err=True)


@app.command()
def device(prefer: str = "auto") -> None:
    """Show which compute device would be used (MPS / CUDA / CPU)."""
    d = select_device(prefer)
    typer.echo(f"{d.name} ({d.reason}; torch {d.torch_version}); "
               f"python {sys.version.split()[0]}; cpus {os.cpu_count()}")


# --------------------------------------------------------------------------- agent (--json)
JsonOpt = Annotated[bool, typer.Option("--json", help="Agent mode: one JSON envelope on stdout, logs on "
                                       "stderr, fixed exit codes (docs/agent-cli.md).")]


@app.command()
def status(
    path: Annotated[Path, typer.Argument(help="Project folder or `histoai analyze --out` folder")] = Path("."),
    json_out: JsonOpt = False,
) -> None:
    """State of the analysis runs (running / done / failed), sections processed and duration."""
    from histoai.agent import AgentError, collect_status, run_json

    if json_out:
        run_json("status", lambda: collect_status(path))
    try:
        runs = collect_status(path)["runs"]
    except AgentError as e:
        typer.echo(f"{e.message} {e.suggestion}", err=True)
        raise typer.Exit(int(e.exit_code)) from e
    for r in runs:
        failed = f"  failed at {r['failed_section']}" if r.get("failed_section") else ""
        typer.echo(f"{r['stain']}: {r['state']}  {r['sections_done']}/{r['sections_total']} sections  "
                   f"{r['duration_s']}s  {r['run_id'] or ''}{failed}")


# --------------------------------------------------------------------------- öneri akışı (#9)
def _proposal_view(p: dict) -> dict:
    return {"proposal_id": p["id"], "status": p["status"], "stain": p["stain"],
            "changed_keys": list(p["diff"]), "n_changes": len(p["diff"])}


@app.command()
def propose(
    set_: Annotated[list[str], typer.Option("--set", help="Setting change KEY=VALUE (dotted key of the stain's "
                                            "parameter model, VALUE as JSON), repeatable")],
    rationale: Annotated[str, typer.Option(help="Why this change")],
    expected: Annotated[str, typer.Option(help="Expected effect")] = "",
    stain: Annotated[str, typer.Option(help="Plugin key (see `histoai plugins`)")] = "wga_ib4",
    path: Annotated[Path, typer.Option(help="Project folder")] = Path("."),
    json_out: JsonOpt = False,
) -> None:
    """Propose a setting change. Writes a pending proposal file; it never changes any setting.
    Only the researcher can approve it, in the UI (exit code 5 = awaiting approval)."""
    from histoai.agent import AgentError, ExitCode, run_json
    from histoai.proposals import create_proposal

    def go() -> tuple:
        values = {}
        for item in set_:
            key, sep, raw = item.partition("=")
            if not sep:
                raise AgentError("invalid_proposal")
            try:
                values[key] = json.loads(raw)
            except ValueError:
                values[key] = raw
        p = create_proposal(path, stain, values, rationale, expected)
        return _proposal_view(p), None, ExitCode.AWAITING_APPROVAL

    if json_out:
        run_json("propose", go)
    try:
        p = go()[0]
    except AgentError as e:
        typer.echo(f"{e.message} {e.suggestion}", err=True)
        raise typer.Exit(int(e.exit_code)) from e
    typer.echo(f"{p['proposal_id']}: {p['status']} ({', '.join(p['changed_keys'])}); approve it in the UI")
    raise typer.Exit(int(ExitCode.AWAITING_APPROVAL))


@app.command()
def proposals(
    path: Annotated[Path, typer.Argument(help="Project folder")] = Path("."),
    json_out: JsonOpt = False,
) -> None:
    """List the setting proposals and their status (bekliyor, onaylandı, reddedildi, kapıdan geçti, kapıda kaldı)."""
    from histoai.agent import AgentError, run_json
    from histoai.proposals import STATUSES, list_proposals

    def go() -> dict:
        if not path.is_dir():
            raise AgentError("project_not_found")
        items = [_proposal_view(p) for p in list_proposals(path)]
        return {"proposals": items, "counts": {s: sum(i["status"] == s for i in items) for s in STATUSES}}

    if json_out:
        run_json("proposals", go)
    try:
        items = go()["proposals"]
    except AgentError as e:
        typer.echo(f"{e.message} {e.suggestion}", err=True)
        raise typer.Exit(int(e.exit_code)) from e
    for i in items:
        typer.echo(f"{i['proposal_id']}: {i['status']}  {', '.join(i['changed_keys'])}")


@app.command()
def explain(
    run: Annotated[str, typer.Argument(help="Run id as `histoai status` reports it (analyze_run_<UTC>)")],
    path: Annotated[Path, typer.Argument(help="Project folder or `histoai analyze --out` folder")] = Path("."),
    json_out: JsonOpt = False,
) -> None:
    """Which settings and which model a run used (numeric/boolean settings only, no data)."""
    from histoai.agent import AgentError, run_json
    from histoai.agent.explain import explain_run

    if json_out:
        run_json("explain", lambda: explain_run(run, path))
    try:
        s, _ = explain_run(run, path)
    except AgentError as e:
        typer.echo(f"{e.message} {e.suggestion}", err=True)
        raise typer.Exit(int(e.exit_code)) from e
    m = s["model"] or {}
    typer.echo(f"{s['stain']}: backend {s['backend']}, model {m.get('name', m.get('kind', '-'))}")
    for r in (*s["settings"], *s["flags"]):
        typer.echo(f"  {r['key']} = {r['value']}")


@app.command("roi-accuracy")
def roi_accuracy(
    path: Annotated[Path, typer.Argument(help="Project folder")] = Path("."),
    json_out: JsonOpt = False,
) -> None:
    """ROI classifier accuracy by animal-wise cross-validation (totals only)."""
    from histoai.agent import AgentError, run_json
    from histoai.roi_classifier import accuracy_from_memory
    from histoai.ui.core import ProjectPaths

    def go() -> dict:
        if not path.is_dir():
            raise AgentError("project_not_found")
        r = accuracy_from_memory(ProjectPaths(path).crops_root)
        return {k: r[k] for k in ("method", "accuracy", "n_labels", "n_animals", "n_folds")}

    if json_out:
        run_json("roi-accuracy", go)
    try:
        r = go()
    except AgentError as e:
        typer.echo(f"{e.message} {e.suggestion}", err=True)
        raise typer.Exit(int(e.exit_code)) from e
    acc = "-" if r["accuracy"] is None else f"{r['accuracy']:.3f}"
    typer.echo(f"{r['method']}: accuracy {acc} ({r['n_labels']} labels, {r['n_animals']} animals, {r['n_folds']} folds)")


# --------------------------------------------------------------------------- ui
UI_THEME = {"theme.base": "dark", "theme.primaryColor": "#4FC3F7", "theme.backgroundColor": "#0E1117",
            "theme.secondaryBackgroundColor": "#1A1F2B", "theme.textColor": "#E6E6E6"}


def ui_command(port: int = 8501, open_browser: bool = True, theme: str = "dark") -> list[str]:
    """The ``streamlit run`` command behind ``histoai ui`` (localhost only, no telemetry)."""
    app_path = Path(__file__).parent / "ui" / "app.py"
    flags = {"server.port": port, "server.address": "localhost", "server.headless": str(not open_browser).lower(),
             "browser.gatherUsageStats": "false", "server.fileWatcherType": "none", "client.toolbarMode": "minimal",
             **(UI_THEME if theme == "dark" else {"theme.base": "light"})}
    return [sys.executable, "-m", "streamlit", "run", str(app_path), *[f"--{k}={v}" for k, v in flags.items()]]


@app.command()
def ui(
    port: Annotated[int, typer.Option(help="Local port")] = 8501,
    browser: Annotated[bool, typer.Option(help="Open the browser automatically")] = True,
    theme: Annotated[str, typer.Option(help="dark | light")] = "dark",
) -> None:
    """Local web UI: inspect .lif files and build the sample sheet, run analyses and view QC,
    launch HITL/Napari tools, aggregate and export for Prism (needs the [ui] extra).
    Runs on localhost only; images are read from disk in place and never uploaded."""
    import importlib.util
    import subprocess

    if importlib.util.find_spec("streamlit") is None:
        typer.echo("The web UI needs Streamlit: pip install -e '.[ui]'", err=True)
        raise typer.Exit(2)
    typer.echo(f"HistoAI UI on http://localhost:{port}  (Ctrl+C to stop)")
    raise typer.Exit(subprocess.call(ui_command(port, browser, theme)))


# --------------------------------------------------------------------------- eval
eval_app = typer.Typer(no_args_is_help=True, help="Compare the program with the researcher's manual measurements.")
app.add_typer(eval_app, name="eval")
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
    from histoai.agent import AgentError, ExitCode, run_json
    from histoai.eval.project import compare_project

    def run():  # noqa: ANN202
        out = compare_project(path, manual, column_map)
        return out, None, ExitCode.OK if out["status"] == "ok" else ExitCode.GATE_FAILED

    if json_out:
        run_json("eval compare", run)
    try:
        out, _, code = run()
    except AgentError as e:
        typer.echo(f"{e.message} {e.suggestion}", err=True)
        raise typer.Exit(int(e.exit_code)) from e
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
    from histoai.agent import AgentError, run_json
    from histoai.eval.split import split_project

    if json_out:
        run_json("eval split", lambda: split_project(path, manual, column_map))
    try:
        out = split_project(path, manual, column_map)
    except AgentError as e:
        typer.echo(f"{e.message} {e.suggestion}", err=True)
        raise typer.Exit(int(e.exit_code)) from e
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
    from histoai.agent import AgentError, run_json
    from histoai.eval.gate import gate_exit_code, gate_project

    def run() -> tuple:
        out = gate_project(path, candidate, current, manual, column_map)
        return out, None, gate_exit_code(out)

    if json_out:
        run_json("eval gate", run)
    try:
        out, _, code = run()
    except AgentError as e:
        typer.echo(f"{e.message} {e.suggestion}", err=True)
        raise typer.Exit(int(e.exit_code)) from e
    typer.echo(f"gate: {out['decision']} ({', '.join(out['reasons'])}); {out['n_test_animals']} test animals, "
               f"{out['ci_level']:.1%} CI, {out['n_sections_missing']} candidate sections missing")
    for r in out["measurements"]:
        if r["change"] == "too_few_animals":
            typer.echo(f"  {r['measurement']}: too few animals ({r['n_animals']} < {out['min_animals']})")
            continue
        bar = "" if r["threshold"] is None else f", replicate bar {r['threshold']:.3g}%"
        typer.echo(f"  {r['measurement']}: {r['change']}  error {r['current_error']:.3g}% -> "
                   f"{r['candidate_error']:.3g}%  diff CI [{r['ci_low']:.3g}, {r['ci_high']:.3g}]  "
                   f"({r['direction']}{bar})")
    old = out["old_sets"]
    typer.echo(f"old approved sets: {old['n_sets']} ({old['n_checked']} checked, {old['n_worse']} worse)")
    if out["more_animals"] is not None:
        typer.echo(f"need about {out['more_animals']} more animals (~{out['more_sections']} sections) measured by hand")
    raise typer.Exit(int(code))


# --------------------------------------------------------------------------- aday koşu ve kapı (#10)
@app.command("proposal-run")
def proposal_run(
    proposal_id: Annotated[str, typer.Argument(help="Proposal id (see `histoai proposals`)")],
    path: Annotated[Path, typer.Option(help="Project folder")] = Path("."),
    json_out: JsonOpt = False,
) -> None:
    """Run a proposal approved in the UI as a candidate on the frozen test animals and put it through the
    eval gate. geçti (exit 0): it becomes the project default; kaldı / veri yetmiyor (exit 4): the default
    stays and the proposal is marked kapıda kaldı. Pending or unverifiable approvals are refused (exit 5)."""
    from histoai.agent import AgentError, run_json
    from histoai.proposals.candidate import run_proposal

    def go() -> tuple:
        summary, code = run_proposal(path, proposal_id)
        return summary, None, code

    if json_out:
        run_json("proposal-run", go)
    try:
        s, _, code = go()
    except AgentError as e:
        typer.echo(f"{e.message} {e.suggestion}", err=True)
        raise typer.Exit(int(e.exit_code)) from e
    typer.echo(f"{s['proposal_id']}: {s['status']} (gate {s['decision']}: {', '.join(s['reasons'])})")
    raise typer.Exit(int(code))


@eval_app.command("points")
def eval_points(
    path: ProjectArg = Path("."),
    tolerance_um: Annotated[float, typer.Option(help="Match distance in micrometres")] = 3.0,
    json_out: JsonOpt = False,
) -> None:
    """Capillary point evaluation: the researcher's marked points (05_manual/capillary_points.csv: hayvan,
    kesit, x_um, y_um) vs the program's counted capillaries, one-to-one within a distance. Reports TP/FP/FN,
    F1 and count error; per-section table goes to 05_manual/points_sections.csv."""
    from histoai.agent import AgentError, ExitCode, run_json
    from histoai.eval.points import points_project

    def run():  # noqa: ANN202
        out = points_project(path, tolerance_um)
        return out, None, ExitCode.OK if out["status"] == "ok" else ExitCode.GATE_FAILED

    if json_out:
        run_json("eval points", run)
    try:
        out, _, code = run()
    except AgentError as e:
        typer.echo(f"{e.message} {e.suggestion}", err=True)
        raise typer.Exit(int(e.exit_code)) from e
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
    from histoai.agent import AgentError, run_json
    from histoai.eval.suggest import suggest_project

    if json_out:
        run_json("eval suggest", lambda: suggest_project(path, n))
    try:
        out = suggest_project(path, n)
    except AgentError as e:
        typer.echo(f"{e.message} {e.suggestion}", err=True)
        raise typer.Exit(int(e.exit_code)) from e
    typer.echo(f"suggested {out['n_suggested']} sections ({out['n_looks_wrong']} look wrong, {out['n_random']} random, "
               f"scope {out['scope']}); list with real names: {out['tables'][0]}")


if __name__ == "__main__":
    app()
