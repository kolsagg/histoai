"""``histoai hitl ...``: crop export, correction import, review GUIs, training, evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
import yaml

hitl_app = typer.Typer(no_args_is_help=True, help="Human-in-the-loop review, ROI masks, Cellpose fine-tuning.")

ModelsDirOpt = Annotated[Path | None, typer.Option(
    "--models-dir", help="Model registry root (else HISTOAI_MODELS_DIR, else ./models)")]


def _params(path: Path | None) -> dict:
    return (yaml.safe_load(path.read_text()) or {}) if path else {}


def _registry(models_dir: Path | None, near: Path | None = None):  # noqa: ANN202
    """Kayıt: açık --models-dir, yoksa ``near`` bir projenin içindeyse proje kaydı, yoksa ./models."""
    from histoai.hitl.registry import ModelRegistry, project_models_dir
    from histoai.ui.core import ProjectPaths

    if models_dir is None and near is not None:
        root = next((d for d in (near.resolve(), *near.resolve().parents)
                     if ProjectPaths(d).sample_sheet.is_file()), None)
        if root is not None:
            return ModelRegistry(project_models_dir(root))
    return ModelRegistry(models_dir)


@hitl_app.command("export-crops")
def export_crops_cmd(
    sheet: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Sample sheet")],
    out: Annotated[Path, typer.Option(help="Crops directory (created; re-export adds/replaces crops)")],
    stain: str = "wga_ib4",
    run: Annotated[Path | None, typer.Option(help="`histoai analyze` output dir: reuse its exact parameters")] = None,
    params: Annotated[Path | None, typer.Option(help="Plugin parameter YAML (ignored with --run)")] = None,
    model: Annotated[str | None, typer.Option(help="Baseline model: classical or a Cellpose model/registry ref")] = None,
    per_section: Annotated[int, typer.Option(help="Crops per section")] = 3,
    crop_um: Annotated[float, typer.Option(help="Crop edge in µm")] = 200.0,
    min_objects: Annotated[int, typer.Option(help="Skip crops where the baseline finds fewer objects")] = 10,
    seed: int = 0,
    animal: Annotated[list[str] | None, typer.Option(help="Only these animals (repeatable)")] = None,
    reader: str = "auto",
) -> None:
    """Sample representative crops from each section with the baseline predicted masks."""
    from histoai.hitl.crops import export_crops, load_run_params
    from histoai.metadata import SampleSheet

    p = load_run_params(run, stain) if run else _params(params)
    if model:
        seg = p.setdefault("segmentation", {})
        seg.update({"backend": "classical"} if model == "classical" else {"backend": "cellpose", "cellpose_model": model})
    m = export_crops(SampleSheet.load(sheet), stain, out, params=p, per_section=per_section, crop_um=crop_um,
                     min_objects=min_objects, seed=seed, animals=animal, reader=reader, run_dir=run)
    typer.echo(f"{len(m)} crops in {out} ({m.animal_id.nunique()} animals). Correct them with "
               f"`histoai hitl review {out}`, then `histoai hitl import {out} --dataset DATASET`.")


@hitl_app.command("import")
def import_cmd(
    crops: Annotated[Path, typer.Argument(exists=True, file_okay=False, help="Crops directory")],
    dataset: Annotated[Path, typer.Option(help="Training dataset directory (created or extended)")],
    masks: Annotated[Path | None, typer.Option(help="Folder of corrected masks named <crop_id>.tif "
                                                     "(default: <crop_id>/corrected_labels.tif)")] = None,
    val_fraction: float = 0.25,
    seed: int = 0,
    group_by: Annotated[str, typer.Option(help="Split unit: animal_id (default) or another metadata column")] = "animal_id",
) -> None:
    """Add corrected crops to a dataset with reproducible, animal-level train/val splits."""
    from histoai.hitl.dataset import import_corrections

    r = import_corrections(crops, dataset, masks_dir=masks, val_fraction=val_fraction, seed=seed, group_by=group_by)
    typer.echo(f"added {r['added']} crops -> {dataset}: train {r['n_train']}, val {r['n_val']}; "
               f"{len(r['skipped_uncorrected'])} without corrections skipped")
    for g, s in sorted(r["splits"].items()):
        typer.echo(f"  {g}: {s}")


@hitl_app.command("review")
def review_cmd(
    crops: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    only_uncorrected: bool = False,
) -> None:
    """Open the Napari crop-correction widget (needs the [gui] extra)."""
    from histoai.hitl.napari_widget import launch_crop_review

    launch_crop_review(crops, only_uncorrected=only_uncorrected)


@hitl_app.command("roi")
def roi_cmd(
    sheet: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    stain: str = "sirius_red",
    animal: Annotated[list[str] | None, typer.Option()] = None,
    masks_dir: Annotated[Path | None, typer.Option(help="Where ROI PNGs go (default: <sheet dir>/roi_masks)")] = None,
    max_px: Annotated[int, typer.Option(help="Preview / mask size (long side)")] = 2048,
    reader: str = "auto",
) -> None:
    """Draw perivascular / exclusion ROI masks in Napari; saves them and updates the sheet."""
    from histoai.hitl.napari_widget import launch_roi_editor
    from histoai.hitl.roi import RoiSession
    from histoai.metadata import SampleSheet

    s = SampleSheet.load(sheet)
    samples = [x for x in s.filter(stain=stain) if not animal or x.animal_id in animal]
    launch_roi_editor([RoiSession(sheet, x, max_px=max_px, reader=reader, masks_dir=masks_dir) for x in samples])


@hitl_app.command("train")
def train_cmd(
    dataset: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    config: Annotated[Path | None, typer.Option(help="Training config YAML (see configs/hitl_train.yaml)")] = None,
    base_model: Annotated[str | None, typer.Option(help="Override base model")] = None,
    epochs: Annotated[int | None, typer.Option()] = None,
    device: Annotated[str | None, typer.Option(help="auto | mps | cuda | cpu")] = None,
    models_dir: ModelsDirOpt = None,
) -> None:
    """Fine-tune Cellpose on the train split and register a new model version."""
    from histoai.hitl.train import TrainConfig, train_model

    data = _params(config)
    data |= {k: v for k, v in {"base_model": base_model, "epochs": epochs, "device": device}.items() if v is not None}
    cfg = TrainConfig.model_validate(data)
    mv = train_model(dataset, cfg, _registry(models_dir, dataset))
    typer.echo(f"registered {mv.ref} -> {mv.path}  (device {mv.info['device']['name']}, "
               f"{mv.info['dataset']['n_train']} train / {mv.info['dataset']['n_val']} val crops)")
    typer.echo(f"evaluate: histoai hitl eval {dataset} --model {mv.ref} --out <dir>")


@hitl_app.command("eval")
def eval_cmd(
    dataset: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    out: Annotated[Path, typer.Option(help="Report directory")],
    model: Annotated[list[str], typer.Option(help="Model(s) to evaluate: registry ref, Cellpose model or classical")],
    baseline: Annotated[list[str] | None, typer.Option(help="Baseline(s), default: classical")] = None,
    split: str = "val",
    iou: Annotated[float, typer.Option(help="IoU threshold for a match")] = 0.5,
    params: Annotated[Path | None, typer.Option(help="Plugin parameter YAML")] = None,
    models_dir: ModelsDirOpt = None,
    record: Annotated[bool, typer.Option(help="Store the metrics in each registry model's model.json")] = True,
) -> None:
    """Benchmark models vs baseline on held-out corrected crops (F1, IoU, CSA error, QC PNGs)."""
    import os

    from histoai.hitl.evaluate import evaluate_models
    from histoai.hitl.registry import ENV_MODELS_DIR, default_models_dir, is_registry_ref

    reg = _registry(models_dir, dataset)  # evaluate_models kaydı ortam değişkeninden çözer
    if models_dir or reg.root != default_models_dir():
        os.environ[ENV_MODELS_DIR] = str(reg.root)
    models = [*(baseline or ["classical"]), *model]
    summary = evaluate_models(dataset, models, out, split=split, iou_threshold=iou, params=_params(params))
    cols = ["model", "n_crops", "precision", "recall", "f1", "mean_matched_iou", "pixel_iou", "csa_rel_err"]
    typer.echo(summary[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if record:
        for m in model:
            if is_registry_ref(m):
                mv = reg.resolve(m)
                row = summary[summary.model == m].iloc[0].to_dict()
                evals = [*mv.info.get("evaluations", []), {"dataset": str(dataset), "split": split, "metrics": row,
                                                          "baselines": baseline or ["classical"]}]
                reg.update_info(mv, evaluations=evals)
    typer.echo(f"report: {out / 'eval_summary.csv'}, comparison PNGs in {out}")


@hitl_app.command("models")
def models_cmd(models_dir: ModelsDirOpt = None, as_json: bool = False) -> None:
    """List registered model versions."""
    reg = _registry(models_dir, Path.cwd())
    items = reg.all()
    if as_json:
        typer.echo(json.dumps([{"ref": m.ref, **m.info} for m in items], indent=2, default=str))
        return
    if not items:
        typer.echo(f"no models in {reg.root}")
    for m in items:
        last = (m.info.get("evaluations") or [{}])[-1].get("metrics", {})
        f1 = f"  F1 {last['f1']:.3f}" if "f1" in last else ""
        typer.echo(f"{m.ref:28s} {m.info.get('created_utc', '')[:19]}  base {m.info.get('base_model', {}).get('model')}"
                   f"  train {m.info.get('dataset', {}).get('n_train')}{f1}")
