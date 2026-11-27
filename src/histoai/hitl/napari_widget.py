"""Napari dock widgets (optional extra ``[gui]``: napari, magicgui, qtpy).

All logic lives in :mod:`histoai.hitl.review` and :mod:`histoai.hitl.roi`; this module only
wires layers and buttons, so the core stays GUI-free and testable headlessly.

* ``histoai hitl review CROPS_DIR``: raw channels + baseline prediction + editable labels;
  "Save corrected" writes ``corrected_labels.tif`` (and moves to the next crop).
* ``histoai hitl roi SHEET --stain sirius_red``: section preview + editable ROI mask
  (1 = perivascular, 2 = exclude); "Save ROI" writes the PNG and updates the sheet's
  ``roi_mask`` column.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from histoai.hitl.review import CropReviewSession
from histoai.hitl.roi import RoiSession

CHANNEL_COLORMAPS = {"wga": "green", "ib4": "magenta", "dapi": "cyan"}


def _require_gui() -> tuple[Any, Any]:
    try:
        import napari
        from magicgui import widgets
    except ImportError as e:
        raise ImportError("The review GUI needs `pip install -e '.[gui]'` (napari, magicgui, qtpy)") from e
    return napari, widgets


def crop_review_widget(viewer: Any, session: CropReviewSession) -> Any:
    _, widgets = _require_gui()
    info = widgets.Label(value="")
    save_next = widgets.PushButton(text="Save corrected + next")
    save = widgets.PushButton(text="Save corrected")
    prev_btn, next_btn = widgets.PushButton(text="◀ Previous"), widgets.PushButton(text="Next ▶")
    reset = widgets.PushButton(text="Reset to prediction")

    def load() -> None:
        meta = session.meta()
        img = session.image()
        viewer.layers.clear()
        px = meta["pixel_size_um"]
        for i, name in enumerate(meta["channels"]):
            viewer.add_image(img[i], name=name, colormap=CHANNEL_COLORMAPS.get(name.lower(), "gray"),
                             blending="additive", scale=(px, px), visible=i == 0 or name.lower() != "dapi")
        viewer.add_labels(session.prediction(), name="prediction (baseline)", scale=(px, px),
                          opacity=0.3, visible=False)
        lab = viewer.add_labels(session.labels_to_edit(), name="corrected (edit me)", scale=(px, px), opacity=0.5)
        viewer.layers.selection.active = lab
        done, total = session.progress()
        info.value = (f"{session.crop_id}\n{meta['animal_id']} {meta['genotype']}/{meta['condition']} "
                      f"{meta['section_id']}   [{session.index + 1}/{len(session.crop_ids)}]   "
                      f"corrected {done}/{total}\n{meta['predictor'].get('backend', '')}")

    def do_save() -> None:
        path = session.save(np.asarray(viewer.layers["corrected (edit me)"].data))
        viewer.status = f"saved {path}"

    save.changed.connect(lambda *_: (do_save(), load()))
    save_next.changed.connect(lambda *_: (do_save(), session.go(1), load()))
    prev_btn.changed.connect(lambda *_: (session.go(-1), load()))
    next_btn.changed.connect(lambda *_: (session.go(1), load()))
    reset.changed.connect(lambda *_: setattr(viewer.layers["corrected (edit me)"], "data", session.prediction()))
    load()
    return widgets.Container(widgets=[info, save_next, save, widgets.Container(
        widgets=[prev_btn, next_btn], layout="horizontal"), reset])


def _set_roi_colors(layer: Any) -> None:
    """Magenta = perivascular, grey = exclude (napari >= 0.5 colormap API, else old ``color``)."""
    colors = {0: "transparent", 1: "magenta", 2: "dimgray", None: "transparent"}
    try:
        from napari.utils.colormaps import DirectLabelColormap

        layer.colormap = DirectLabelColormap(color_dict=colors)
    except (ImportError, TypeError, AttributeError):
        try:
            layer.color = colors
        except Exception:  # noqa: BLE001  cosmetic only
            pass


def roi_widget(viewer: Any, sessions: list[RoiSession]) -> Any:
    _, widgets = _require_gui()
    names = [f"{s.sample.animal_id} / {s.sample.section_id}" for s in sessions]
    pick = widgets.ComboBox(choices=names, label="section")
    update_sheet = widgets.CheckBox(value=True, text="update sample sheet roi_mask")
    save = widgets.PushButton(text="Save ROI")
    help_text = widgets.Label(value="Paint label 1 = perivascular, 2 = exclude (folds, valves);\n"
                                    "0 = automatic. Brush size in the layer controls.")
    current: dict[str, RoiSession] = {}

    def load(name: str) -> None:
        s = sessions[names.index(name)]
        current["s"] = s
        viewer.layers.clear()
        sc = (s.pixel_um, s.pixel_um)
        viewer.add_image(s.preview, name="section", rgb=True, scale=sc)
        lab = viewer.add_labels(s.mask, name="roi (1 perivascular, 2 exclude)", scale=sc, opacity=0.45)
        _set_roi_colors(lab)
        lab.selected_label = 2
        viewer.layers.selection.active = lab

    def do_save() -> None:
        s = current["s"]
        s.mask = np.asarray(viewer.layers["roi (1 perivascular, 2 exclude)"].data).astype(np.uint8)
        path = s.save(update_sheet=update_sheet.value)
        viewer.status = f"saved {path}" + (" and updated the sample sheet" if update_sheet.value else "")

    pick.changed.connect(load)
    save.changed.connect(lambda *_: do_save())
    load(names[0])
    return widgets.Container(widgets=[pick, help_text, update_sheet, save])


def launch_crop_review(crops_dir: Path, *, only_uncorrected: bool = False) -> None:
    napari, _ = _require_gui()
    viewer = napari.Viewer(title="HistoAI crop review")
    viewer.window.add_dock_widget(crop_review_widget(viewer, CropReviewSession(crops_dir, only_uncorrected=only_uncorrected)),
                                  name="HistoAI review", area="right")
    napari.run()


def launch_roi_editor(sessions: list[RoiSession]) -> None:
    napari, _ = _require_gui()
    viewer = napari.Viewer(title="HistoAI ROI masks")
    viewer.window.add_dock_widget(roi_widget(viewer, sessions), name="HistoAI ROI", area="right")
    napari.run()
