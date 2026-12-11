"""HistoAI local web UI (Streamlit). Start with ``histoai ui``.

Everything lives in one **Project Folder** chosen in the sidebar (``01_analysis``,
``02_hitl_crops``, ``03_models``, ``04_results``, see :class:`histoai.ui.core.ProjectPaths`).
Each tab shows only its main workflow; secondary controls and path overrides sit in a
collapsed "Advanced settings" expander. All logic lives in :mod:`histoai.ui.core`; analysis
runs as the regular ``histoai`` CLI in a subprocess. Image files are referenced by local path
only and are never uploaded.
"""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from histoai import __version__
from histoai.metadata import SampleSheet
from histoai.plugins import available_plugins
from histoai.ui import core

st.set_page_config(page_title="HistoAI", page_icon="🔬", layout="wide")
S = st.session_state
_V = tuple(int(x) for x in st.__version__.split(".")[:2])
WIDE: dict = {"width": "stretch"} if _V >= (1, 50) else {"use_container_width": True}  # API renamed in 1.5x
PLUGINS = sorted(available_plugins())
LOG_DIR = Path(os.environ.get("HISTOAI_UI_LOG_DIR", Path.home() / ".cache" / "histoai" / "ui_logs"))


# ------------------------------------------------------------------ small widgets
def _browse_into(key: str, kind: str, multiple: bool, exts: tuple[str, ...], prompt: str) -> None:
    paths = core.browse(kind, prompt, multiple, exts)
    if paths:
        S[key] = "\n".join(paths) if multiple else paths[0]
    else:
        S[f"{key}__msg"] = "No path chosen (or no native dialog available here): type or paste the path."


def path_input(label: str, key: str, *, kind: str = "file", multiple: bool = False, exts: tuple[str, ...] = (),
               default: str = "", help: str | None = None, stacked: bool = False) -> str:  # noqa: A002
    """Local path text box + "Browse…" (native dialog on this computer; nothing is uploaded).
    ``stacked`` puts the button under the box (narrow sidebar)."""
    S.setdefault(key, default)
    c1, c2 = (st.container(), st.container()) if stacked else st.columns([6, 1], vertical_alignment="bottom")
    with c1:
        widget = st.text_area if multiple else st.text_input
        kw = {"height": 90} if multiple else {}
        widget(label, key=key, help=help, **kw)
    with c2:
        st.button("Browse…", key=f"{key}__browse", on_click=_browse_into,
                  args=(key, kind, multiple, exts, label), **WIDE)
    if msg := S.pop(f"{key}__msg", None):
        st.caption(msg)
    return str(S[key]).strip()


def show_live(box, live_dir: Path, since: float, final: bool = False) -> None:  # noqa: ANN001
    """Draw the live tile preview (or, when ``final``, the finished section's QC overview)."""
    stat = core.live_status(live_dir, since)
    if stat is None:
        return
    cap = core.live_caption(stat)
    qc = stat.get("qc_image")
    if final and qc and Path(qc).is_file():
        box.image(str(qc), caption=f"Final QC · {Path(qc).parent.name} · {cap}", **WIDE)
        return
    png = stat.get("png")
    if not png:
        box.caption(cap)
        return
    try:
        data = Path(png).read_bytes()  # bytes, not a path: no file handle held, no stale cache
    except OSError:
        return
    box.image(data, caption=f"Live: {cap}", **WIDE)




def run_cli(cmd: list[str], label: str, total: int | None = None, live_dir: Path | None = None) -> int:
    """Run a histoai command with a live status box, progress bar and log tail. With
    ``live_dir``, the analysis' ``live_progress.png`` is shown and refreshed every 2.5 s."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_{cmd[3] if len(cmd) > 3 else 'run'}.log"
    lines: list[str] = []
    done = 0
    t0 = time.time()
    live_box = st.empty() if live_dir is not None else None
    on_tick = (lambda: show_live(live_box, live_dir, t0)) if live_dir is not None else None
    with st.status(label, expanded=True) as status:
        if S.get("show_cli"):
            st.code(" ".join(cmd[1:]).replace("-m histoai.cli", "histoai"), language="bash")
        bar = st.progress(0.0) if total else None
        box = st.empty()

        def on_line(line: str) -> None:
            nonlocal done
            lines.append(line)
            if total and core.is_section_line(line):
                done += 1
                bar.progress(min(done / total, 1.0), text=f"{done}/{total} sections · {time.time() - t0:.0f}s")
            box.code("\n".join(lines[-25:]) or "…", language="text")

        rc = core.run_streaming(cmd, on_line, on_tick=on_tick, tick_s=2.5)
        if live_dir is not None:
            show_live(live_box, live_dir, t0, final=rc == 0)
        log_path.write_text("\n".join(lines))
        if rc == 0:
            status.update(label=f"{label}: done in {time.time() - t0:.0f}s", state="complete", expanded=False)
        else:
            status.update(label=f"{label}: failed (exit {rc}), see log", state="error", expanded=True)
    st.caption(f"log: {log_path}")
    return rc


def gallery(paths: list[Path] | list[str], captions: list[str] | None = None, cols: int = 3) -> None:
    grid = st.columns(cols)
    for i, p in enumerate(paths):
        with grid[i % cols]:
            st.image(str(p), caption=captions[i] if captions else Path(p).name, **WIDE)


def advanced(topic: str = ""):  # noqa: ANN201
    """The collapsed per-tab expander for secondary controls (simple mode by default)."""
    return st.expander("Advanced settings" + (f" · {topic}" if topic else ""), expanded=False)


def override(label: str, key: str, default: Path | None, *, kind: str = "folder",
             exts: tuple[str, ...] = ()) -> Path | None:
    """Optional path override (inside "Advanced settings"); empty = the project default."""
    v = path_input(label, key, kind=kind, exts=exts,
                   help=f"Leave empty to use {default}" if default else "No project folder chosen")
    return Path(v).expanduser() if v else default


def resolved(key: str, default: Path | None) -> Path | None:
    """Value of an override path widget (before it is drawn), else the project default."""
    v = str(S.get(key) or "").strip()
    return Path(v).expanduser() if v else default


def need_project() -> None:
    st.info("Choose a **Project Folder** in the sidebar: every tab reads and writes inside it.")


def rel(p: Path | None) -> str:
    """Path shown relative to the project folder when inside it."""
    if p is None:
        return "—"
    try:
        return str(Path(p).relative_to(P.root)) if P else str(p)
    except ValueError:
        return str(p)


def roi_teaching_panel(project: core.ProjectPaths) -> None:
    """Tab 3: uncertain Smart ROI tiles -> Approve / Reject -> 02_hitl_crops/roi_memory.json."""
    tiles = core.uncertain_tiles(project)
    mem = core.roi_memory_stats(project)
    st.markdown(f"**ROI teaching** · {len(tiles)} uncertain tiles from the Smart ROI gate · memory: {mem['n']} examples "
                f"({mem['approved']} approved / {mem['rejected']} rejected)")
    if tiles.empty:
        st.caption("Uncertain tiles appear here after an analysis with the Smart ROI gate (tab 2). Every decision "
                   "is added to `02_hitl_crops/roi_memory.json` and used from the next analysis on.")
        st.divider()
        return
    n_show = int(S.get("t3_roi_show", 9))
    cols = st.columns(3)
    for i, t in enumerate(tiles.head(n_show).itertuples()):
        with cols[i % 3]:
            st.image(str(t.png), **WIDE)
            score = f"{t.final_score:.2f}" if isinstance(t.final_score, int | float) else "–"
            mscore = f"{t.memory_score:.2f}" if isinstance(t.memory_score, int | float) else "–"
            st.caption(f"`{t.section_id}` · score {score} (morphology/memory {mscore})  \n"
                       f"decided by: **{t.method or 'rules'}**"
                       + (f"  \nsuspected: {t.reason}" if t.reason else ""))
            b1, b2 = st.columns(2)
            if b1.button("Approve Transverse ROI", key=f"roi_ok_{t.tile_id}", **WIDE):
                core.roi_feedback(project, t.json, accepted=True)
                st.rerun()
            if b2.button("Reject Artifact", key=f"roi_no_{t.tile_id}", **WIDE):
                core.roi_feedback(project, t.json, accepted=False)
                st.rerun()
    if len(tiles) > n_show and st.button(f"Show more ({len(tiles) - n_show} left)", key="t3_roi_more"):
        S["t3_roi_show"] = n_show + 9
        st.rerun()
    st.divider()


# ------------------------------------------------------------------ sidebar: the project folder
with st.sidebar:
    st.title("🔬 HistoAI")
    st.caption(f"v{__version__} · local only, files are read in place")
    S.setdefault("project", os.environ.get("HISTOAI_PROJECT", ""))
    project_txt = path_input("Project Folder", "project", kind="folder",
                             help="One folder per study, e.g. ~/Desktop/HFpEF_Cohort (best on the external SSD). "
                                  "Sub-folders 01_analysis … 04_results are created automatically.",
                             stacked=True)
    P: core.ProjectPaths | None = None
    if project_txt:
        try:
            P = core.project_paths(project_txt)
        except OSError as e:
            st.error(f"Cannot use this folder: {e}")
    if P:
        os.environ["HISTOAI_MODELS_DIR"] = str(P.models)  # registry for this UI and every CLI it starts
        os.environ["HISTOAI_PROJECT"] = str(P.root)  # Smart ROI gate: 02_hitl_crops/uncertain_tiles + roi_memory.json
        st.markdown("\n".join(f"- `{rel(d)}/`" for d in (P.analysis, P.crops_root, P.models, P.results))
                    + f"\n- `{P.sample_sheet.name}` {'✓' if P.sample_sheet.exists() else '(not saved yet)'}")
        if st.button("Open project folder", key="sb_open", **WIDE):
            core.open_folder(P.root)
    with st.expander("Advanced settings", expanded=False):
        st.selectbox("Image reader", ["auto", "bioio-lif", "readlif", "ometiff"], key="reader",
                     help="auto = bioio-lif, falling back to readlif for .lif")
        st.toggle("Show CLI commands", key="show_cli",
                  help="Show the equivalent `histoai …` command of every run (to repeat it in a terminal)")
    S.setdefault("reader", "auto")

tab1, tab2, tab3, tab4 = st.tabs(["1 · Images & sample sheet", "2 · Analyze & QC", "3 · Train (HITL)",
                                  "4 · Results"])

# ================================================================== TAB 1
with tab1:
    if P and P.sample_sheet.exists() and S.get("_sheet_loaded_for") != str(P.root):
        S.sheet_base = core.load_sheet_for_editing(P.sample_sheet)  # continue where you left off
        S.sheet_v = S.get("sheet_v", 0) + 1
    S["_sheet_loaded_for"] = str(P.root) if P else None

    st.subheader("1 · Select the .lif folder")
    folder = path_input("Folder with .lif / OME-TIFF files", "t1_folder", kind="folder")
    with advanced():
        extra = path_input("More files or folders (one per line)", "t1_paths", kind="file", multiple=True,
                           exts=(".lif", ".tif", ".tiff"))
        a1, a2 = st.columns([3, 1], vertical_alignment="bottom")
        chan = a1.text_input("Channel order for fluorescence files", key="t1_chan", placeholder="WGA,IB4,DAPI",
                             help="Needed when LAS X channel names are only LUT colours (Green/Red/Gray).")
        recursive = a2.checkbox("Search sub-folders", value=True, key="t1_rec")
        f1, f2, f3, f4 = st.columns([1, 1, 1, 2])
        hide_ov = f1.toggle("Hide overview / navigator", value=True, key="t1_hide_ov")
        hide_tiles = f2.toggle("Hide unmerged tiles", value=True, key="t1_hide_tiles",
                               help="Tile scans for which LAS X also saved a Merged series")
        min_px = f3.number_input("Min size (px)", 0, 100000, 0, step=256, key="t1_min_px")
        text = f4.text_input("Filter by name", placeholder="e.g. TileScan, M03, quad", key="t1_filter")
    sources = [x for x in [folder, *extra.splitlines()] if x.strip()]
    if st.button("List series", type="primary", disabled=not sources):
        try:
            files = core.find_images(sources, recursive=recursive)
            with st.spinner(f"Reading metadata of {len(files)} file(s)…"):
                df, errs = core.list_series(files, reader=S.reader,
                                            channel_order=[c.strip() for c in chan.split(",") if c.strip()] or None)
            S.series_df, S.series_errors = df, errs
        except FileNotFoundError as e:
            st.error(str(e))

    series_df: pd.DataFrame | None = S.get("series_df")
    if errs := S.get("series_errors", []):
        with st.expander(f"⚠ {len(errs)} file(s) could not be read (e.g. label images without µm/px)"):
            st.code("\n".join(errs), language="text")
    if series_df is not None and len(series_df):
        shown = core.filter_series(series_df, hide_overview=hide_ov, hide_unmerged_tiles=hide_tiles, text=text,
                                   min_px=int(min_px)).copy()
        st.caption(f"{len(shown)} of {len(series_df)} series shown · kinds: "
                   + ", ".join(f"{k} {n}" for k, n in series_df.kind.value_counts().items()))
        shown.insert(0, "select", False)
        sel = st.data_editor(
            shown.drop(columns=["file"]), hide_index=True, **WIDE, key="t1_series_editor",
            disabled=[c for c in shown.columns if c != "select"],
            column_config={"select": st.column_config.CheckboxColumn("✓", help="Add to the sample sheet")})
        picked = shown.loc[sel["select"].to_numpy()]

        with st.expander(f"Thumbnails ({len(picked) or len(shown)} series)", expanded=False):
            src_df = picked if len(picked) else shown
            n_max = len(src_df) if len(src_df) in (0, 1) else st.slider(
                "How many", 1, min(60, len(src_df)), min(12, len(src_df)), key="t1_nthumb")
            if st.button("Render thumbnails"):
                paths, caps = [], []
                prog = st.progress(0.0)
                for i, (_, r) in enumerate(src_df.head(n_max).iterrows()):
                    try:
                        paths.append(core.thumbnail(r.file, int(r.series_index), core.default_cache_dir(),
                                                    reader=S.reader))
                        caps.append(f"{r.file_name} · {r.series}\n{r.Y}x{r.X}px · {r.um_per_px} µm/px · {r.channels}")
                    except Exception as e:  # noqa: BLE001
                        st.warning(f"{r.file_name} / {r.series}: {e}")
                    prog.progress((i + 1) / n_max)
                gallery(paths, caps, cols=4)

        d1, d2, d3, d4 = st.columns(4)
        def_org = d1.selectbox("Organ for new rows", [""] + core.ORGANS, key="t1_def_organ")
        def_stain = d2.selectbox("Stain for new rows", [""] + PLUGINS, key="t1_def_stain")
        def_cond = d3.text_input("Condition for new rows", key="t1_def_cond")
        def_geno = d4.text_input("Genotype for new rows", key="t1_def_geno")
        if st.button(f"➕ Add {len(picked)} selected series to the sheet", disabled=not len(picked)):
            new = core.draft_sheet(picked, {"organ": def_org, "stain": def_stain, "condition": def_cond,
                                            "genotype": def_geno, "channel_order": chan})
            base = S.get("sheet_current", pd.DataFrame(columns=core.SHEET_COLUMNS))
            have = set(zip(base.get("file", []), base.get("series", []), strict=False))
            new = new[[(f, s) not in have for f, s in zip(new.file, new.series, strict=True)]]
            S.sheet_base = core.renumber_sections(pd.concat([base, new], ignore_index=True))
            S.sheet_v = S.get("sheet_v", 0) + 1
            st.rerun()

    st.divider()
    st.subheader("2 · Review and save sample_sheet.csv")
    base = S.get("sheet_base")
    if base is None or base.empty:
        st.info("List the series above, tick the ones to analyse and add them.")
    else:
        with st.expander("Batch fill", expanded=False):
            b = st.columns(6)
            vals = {"animal_id": b[0].text_input("animal_id", key="bf_a"), "genotype": b[1].text_input("genotype", key="bf_g"),
                    "condition": b[2].text_input("condition", key="bf_c"),
                    "organ": b[3].selectbox("organ", [""] + core.ORGANS, key="bf_o"),
                    "stain": b[4].selectbox("stain", [""] + PLUGINS, key="bf_s"),
                    "channel_order": b[5].text_input("channel_order", key="bf_ch")}
            current = S.get("sheet_current", base)
            r1, r2, r3, r4 = st.columns([3, 1, 1, 1], vertical_alignment="bottom")
            rows = r1.multiselect("Rows (empty = all kept rows)", list(range(1, len(current) + 1)), key="bf_rows")
            only_empty = r2.checkbox("Only empty cells", key="bf_empty")
            if r3.button("Apply", **WIDE):
                S.sheet_base = core.batch_fill(current, vals, [r - 1 for r in rows] or None, only_empty)
                S.sheet_v = S.get("sheet_v", 0) + 1
                st.rerun()
            if r4.button("Renumber S1, S2…", **WIDE,
                         help="Section IDs per animal × organ × stain, in table order"):
                S.sheet_base = core.renumber_sections(current, overwrite=True)
                S.sheet_v = S.get("sheet_v", 0) + 1
                st.rerun()

        edited = st.data_editor(
            base, key=f"sheet_editor_{S.get('sheet_v', 0)}", num_rows="dynamic", **WIDE,
            column_config={
                "keep": st.column_config.CheckboxColumn("keep", default=True),
                "organ": st.column_config.SelectboxColumn("organ", options=core.ORGANS),
                "stain": st.column_config.SelectboxColumn("stain", options=PLUGINS),
                "file": st.column_config.TextColumn("file", width="medium"),
                "pixel_size_um": st.column_config.TextColumn("pixel_size_um", help="Only to override bad metadata"),
            })
        S.sheet_current = edited
        check = core.validate_sheet(edited)
        if check.ok:
            animals = check.sheet.animals()
            st.success(f"Valid: {len(check.sheet.samples)} sections, {animals.animal_id.nunique()} animals, "
                       f"stains {', '.join(sorted({s.stain for s in check.sheet.samples}))}")
        for e in check.errors:
            st.error(e)
        for w in check.warnings:
            st.warning(w)

    with advanced("sample sheet"):
        ex = path_input("Load another sample_sheet.csv for editing", "t1_existing", exts=(".csv",))
        if st.button("Load for editing", disabled=not ex):
            S.sheet_base = core.load_sheet_for_editing(ex)
            S.sheet_v = S.get("sheet_v", 0) + 1
            st.rerun()
        save_dir = path_input("Save to a different folder", "t1_save_dir", kind="folder",
                              help="Leave empty to save <Project Folder>/sample_sheet.csv (the previous one is backed up)")
        o1, o2 = st.columns([3, 1], vertical_alignment="bottom")
        save_name = o1.text_input("File name", "sample_sheet.csv", key="t1_save_name")
        overwrite = o2.checkbox("Overwrite", key="t1_overwrite")

    if base is not None and not base.empty:
        target = Path(save_dir).expanduser() / save_name if save_dir else (P.sample_sheet if P else None)
        if st.button(f"💾 Save {rel(target) if target else 'sample_sheet.csv'}", type="primary",
                     disabled=not (check.ok and target)):
            try:
                if save_dir:
                    path, backup = core.save_sheet(edited, save_dir, save_name, overwrite=overwrite), None
                else:
                    path, backup = core.save_project_sheet(edited, P)  # type: ignore[arg-type]
                S.t2_sheet = S.t3_sheet = str(path) if save_dir else ""
                st.success(f"Saved {path}." + (f" Previous version backed up to {rel(backup)}." if backup else "")
                           + " Tabs 2 and 3 use it.")
            except (ValueError, FileExistsError) as e:
                st.error(str(e))
        if not P and not save_dir:
            need_project()

# ================================================================== TAB 2
with tab2:
    st.subheader("Run analysis")
    sheet_p = resolved("t2_sheet", P.sample_sheet if P else None)
    out_p = resolved("t2_out", P.analysis if P else None)
    sheet_ok = None
    if sheet_p and sheet_p.is_file():
        try:
            sheet_ok = SampleSheet.load(sheet_p)
        except Exception as e:  # noqa: BLE001
            st.error(f"Sample sheet invalid: {e}")
    elif P:
        st.info("Save the sample sheet in tab 1 first.")
    else:
        need_project()
    stains = sorted({s.stain for s in sheet_ok.samples}) if sheet_ok else []
    overrides: dict[str, dict] = {}
    stain, animals = "all", []
    with advanced():
        override("Sample sheet", "t2_sheet", P.sample_sheet if P else None, kind="file", exts=(".csv",))
        override("Output folder", "t2_out", P.analysis if P else None)
        if sheet_ok:
            a1, a2 = st.columns(2)
            stain = a1.selectbox("Stain", ["all", *stains], key="t2_stain",
                                 help="all = every stain in the sheet, each into <output>/<stain>/")
            animals = a2.multiselect("Only these animals (optional)", sorted({s.animal_id for s in sheet_ok.samples}),
                                     key="t2_animals")
            run_stains = stains if stain == "all" else [stain]
            st.markdown("**Parameters** (defaults = validated plugin defaults + project defaults; only changes are saved)")
            for st_key in run_stains:
                st.markdown(f"*{st_key}*")
                proj_dir = sheet_p.parent
                try:
                    defaults = core.param_defaults(st_key, proj_dir)
                except Exception as e:  # noqa: BLE001 - bozuk/imzasız dosya: analiz de durur, burada uyarılır
                    st.error(str(getattr(e, "message", e)))
                    proj_dir, defaults = None, core.param_defaults(st_key)
                values = {}
                cols = st.columns(4)
                for i, ctl in enumerate(core.PARAM_CONTROLS.get(st_key, [])):
                    col = cols[i % 4]
                    k = f"p_{st_key}_{ctl.path}"
                    if ctl.kind == "choice":
                        values[ctl.path] = col.selectbox(ctl.label, ctl.choices,
                                                         index=ctl.choices.index(defaults[ctl.path]), key=k)
                    else:
                        values[ctl.path] = col.number_input(ctl.label, value=float(defaults[ctl.path]),
                                                            min_value=ctl.min, max_value=ctl.max, step=ctl.step, key=k)
                model = None
                if "segmentation" in available_plugins()[st_key].Params.model_fields:
                    model = st.selectbox(f"Segmentation model ({st_key})",
                                         ["classical", *core.registered_models(st_key), "cyto3"], key=f"p_{st_key}_model",
                                         help="Fine-tuned models from tab 3 (03_models) or built-in cyto3")
                try:
                    overrides[st_key] = core.merge(core.param_overrides(st_key, values, proj_dir),
                                                   core.model_params(st_key, model))
                except Exception as e:  # noqa: BLE001
                    st.error(f"{st_key}: {e}")
            if any(overrides.values()):
                st.json(overrides, expanded=False)
    if sheet_ok and "wga_ib4" in (stains if stain == "all" else [stain]):
        smart = st.toggle("🧠 Smart ROI gate (wga_ib4): skip longitudinal / papillary / lumen / fold tiles before segmentation",
                          value=True, key="t2_smart_roi",
                          help="Tissue tiles are scored by a local classifier trained on your ROI clicks (tab 3; "
                               "rule-based until enough clicks). Uncertain tiles are kept and saved for review in "
                               "02_hitl_crops/uncertain_tiles/.")
        if smart:
            st.caption(f"ROI memory: {core.roi_memory_stats(P)['n'] if P else 0} examples")
        else:
            overrides["wga_ib4"] = core.merge(overrides.get("wga_ib4", {}), {"use_smart_roi": False})
    if sheet_ok:
        st.caption(f"Sample sheet `{rel(sheet_p)}` · results go to `{rel(out_p)}/`")
        n_total = core.count_sections(sheet_p, stain, animals)
        if st.button(f"▶ Run analysis · {n_total} sections", type="primary", disabled=not out_p):
            work = P.internal if P and out_p == P.analysis else out_p
            pfile = core.write_params(overrides, work / "_ui_params.yaml", all_stains=stain == "all")
            rc = run_cli(core.analyze_cmd(sheet_p, out_p, stain, pfile, animals=animals),
                         "histoai analyze", total=n_total, live_dir=out_p)
            if rc == 0:
                st.success("Done. Check the QC images below, then export the final tables in tab 4.")

    st.divider()
    st.subheader("QC viewer")
    with advanced("QC viewer"):
        view_p = override("Analysis folder to view", "t2_view", out_p if sheet_ok else (P.analysis if P else None))
    runs = core.find_runs(view_p) if view_p else []
    if view_p and not runs:
        st.caption("No analysis results yet.")
    if runs:
        run = Path(st.selectbox("Run", runs, format_func=lambda p: rel(Path(p)), key="t2_run")) if len(runs) > 1 \
            else runs[0]
        qc = core.qc_images(run)
        if len(qc):
            q1, q2 = st.columns(2)
            animal = q1.selectbox("Animal", sorted(qc.animal_id.unique()), key="t2_qc_animal")
            sections = sorted(qc[qc.animal_id == animal].section.unique())
            section = q2.selectbox("Section", sections, key="t2_qc_section")
            sub = qc[(qc.animal_id == animal) & (qc.section == section)]
            gallery(sub.path.tolist(), sub.image.tolist(), cols=2)
        with st.expander("Section table", expanded=False):
            st.dataframe(core.run_sections(run), **WIDE, hide_index=True)

# ================================================================== TAB 3
with tab3:
    import importlib.util

    has_gui = importlib.util.find_spec("napari") is not None
    has_ml = importlib.util.find_spec("cellpose") is not None
    if not has_gui or not has_ml:
        st.info(("Napari not installed: pip install -e '.[gui]'. " if not has_gui else "")
                + ("Cellpose not installed: pip install -e '.[ml]'." if not has_ml else ""))
    if not P:
        need_project()
    hitl_stains = [p for p in PLUGINS if available_plugins()[p].hitl_target]
    with advanced():
        e1, e2, e3, e4 = st.columns(4)
        hstain = e1.selectbox("Stain", hitl_stains, key="t3_stain")
        per_section = e2.number_input("Crops per section", 1, 50, 3, key="t3_per_section")
        crop_um = e3.number_input("Crop edge (µm)", 50.0, 2000.0, 200.0, step=25.0, key="t3_crop_um")
        min_obj = e4.number_input("Min objects per crop", 0, 500, 10, key="t3_min_obj")
        t1c, t2c, t3c, t4c, t5c = st.columns(5)
        val_frac = t1c.number_input("Validation fraction", 0.05, 0.9, 0.25, step=0.05, key="t3_val_frac")
        base_model = t2c.selectbox("Base model", ["cyto3", *core.registered_models(hstain), "cpsam"], key="t3_base")
        epochs = t3c.number_input("Epochs", 1, 2000, 100, key="t3_epochs")
        device = t4c.selectbox("Device", ["auto", "mps", "cuda", "cpu"], key="t3_device")
        diam = t5c.number_input("Typical diameter (µm)", 1.0, 500.0,
                                {"wga_ib4": 18.0, "laminin_csa": 45.0, "adipocyte_area": 60.0}.get(hstain, 18.0),
                                key="t3_diam")
        hsheet = override("Sample sheet", "t3_sheet", P.sample_sheet if P else None, kind="file", exts=(".csv",))
        hrun = override("Analysis run to sample from (reuses its exact parameters)", "t3_run",
                        P.stain_run(hstain) if P else None)
        crops = override("Crops folder", "t3_crops", P.crops if P else None)
        dataset = override("Training dataset folder", "t3_dataset", P.dataset if P else None)
        if st.button("Open Sirius Red ROI painter (Napari)", disabled=not (hsheet and hsheet.is_file() and has_gui)):
            core.launch_detached(core.cli_cmd("hitl", "roi", hsheet, "--stain", "sirius_red"), LOG_DIR / "napari_roi.log")
            st.success("Napari is starting. Masks are saved and written into the sample sheet.")

    if P:
        roi_teaching_panel(P)

    n_crops = len(list(crops.glob("*/crop.json"))) if crops and crops.is_dir() else 0
    n_fixed = len(list(crops.glob("*/corrected_labels.tif"))) if crops and crops.is_dir() else 0
    st.markdown("**1 · Export crops** with the current model's masks"
                + (f" · {n_crops} crops in `{rel(crops)}/`" if n_crops else ""))
    if st.button("Export crops", disabled=not (hsheet and hsheet.is_file() and crops)):
        args = ["hitl", "export-crops", hsheet, "--out", crops, "--stain", hstain, "--per-section", str(per_section),
                "--crop-um", str(crop_um), "--min-objects", str(min_obj)]
        if hrun:
            args += ["--run", hrun]
        run_cli(core.cli_cmd(*args), "Export crops")

    st.markdown("**2 · Open in Napari** and correct the masks (separate window on this computer)"
                + (f" · {n_fixed}/{n_crops} corrected" if n_crops else ""))
    if st.button("Open in Napari", disabled=not (n_crops and has_gui)):
        core.launch_detached(core.cli_cmd("hitl", "review", crops), LOG_DIR / "napari_review.log")
        st.success("Napari is starting. Save each crop there, then train below.")

    st.markdown("**3 · Train custom model** on the corrected crops (train/val split by animal; saved to "
                f"`{rel(P.models) if P else '03_models'}/`)")
    if st.button("Train custom model", type="primary", disabled=not (n_fixed and dataset and has_ml)):
        rc = run_cli(core.cli_cmd("hitl", "import", crops, "--dataset", dataset, "--val-fraction", str(val_frac)),
                     "Import corrections")
        if rc == 0 and (dataset / "dataset.json").exists():
            import yaml

            cfg = core.train_config(dataset, base_model=base_model, epochs=int(epochs), device=device, diameter_um=diam)
            cfg_path = dataset / "_ui_train.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            if run_cli(core.cli_cmd("hitl", "train", dataset, "--config", cfg_path), "Fine-tune Cellpose") == 0:
                st.success("Model registered. Pick it under Segmentation model in tab 2 › Advanced settings.")

    if dataset and (dataset / "dataset.json").exists():
        info = core.dataset_summary(dataset)
        n_animals = sum(info["groups_per_split"].values())
        st.caption(f"Dataset: {info['n_crops']} crops · {info['stain']} / {info['organ']} · animals per split "
                   f"{info['groups_per_split']}")
        if n_animals >= 2 and info["groups_per_split"].get("val", 0):
            with advanced("held-out evaluation"):
                st.markdown("**Held-out evaluation** (validation animals only)")
                models = st.multiselect("Models", core.registered_models(info["stain"]), key="t3_eval_models")
                eval_out = override("Evaluation report folder", "t3_eval_out", P.eval if P else dataset.parent / "eval")
                if st.button("Evaluate", disabled=not (models and eval_out)):
                    args = ["hitl", "eval", dataset, "--out", eval_out, "--baseline", "classical"]
                    for m in models:
                        args += ["--model", m]
                    run_cli(core.cli_cmd(*args), "Evaluate models")
                if eval_out and (eval_out / "eval_summary.csv").exists():
                    st.dataframe(pd.read_csv(eval_out / "eval_summary.csv"), hide_index=True)
                    gallery(core.eval_images(eval_out)[:12], cols=1)

# ================================================================== TAB 4
with tab4:
    st.subheader("Final tables")
    with advanced():
        ana = override("Analysis folder", "t4_runs_root", P.analysis if P else None)
        res_p = override("Results folder", "t4_out", P.results if P else None)
        g1, g2, g3, g4 = st.columns([3, 1, 1, 1])
        group_order = g1.text_input("Prism column order (optional)", placeholder="Sham_WT,HFpEF_WT,HFpEF_MusclinKO",
                                    key="t4_groups", help="Default: controls first, WT first")
        ref = g2.text_input("Reference organ", "heart", key="t4_ref")
        min_an = g3.number_input("Min animals", 3, 100, 5, key="t4_min")
        corr_by = g4.selectbox("Also within", ["condition", "genotype", ""], key="t4_by",
                               format_func=lambda x: x or "(off)")
    if not (ana and res_p):
        need_project()
    found = core.find_runs(ana) if ana else []
    st.caption(f"{len(found)} analysis run(s) in `{rel(ana)}/` → `{rel(res_p)}/`: summary_by_animal.csv, "
               "qc_images/, prism_tables/")
    if st.button("📦 Export final tables", type="primary", disabled=not (found and res_p)):
        run_cli(core.export_cmd(ana, res_p, group_order, ref, int(min_an), corr_by), "histoai export-results")

    res = core.load_results(res_p) if res_p else None
    if res:
        info = res["info"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Animals", info["n_animals"])
        m2.metric("Sections", info["n_sections"])
        m3.metric("Groups", len(info["groups"]))
        m4.metric("QC images", len(res["qc_images"]))
        b1, b2, b3 = st.columns(3)
        if b1.button(f"Open {rel(res_p)}/", key="t4_open", **WIDE):
            core.open_folder(res_p)
        b2.download_button("Download summary_by_animal.csv", res["summary"].read_bytes(), "summary_by_animal.csv",
                           "text/csv", **WIDE)
        b3.download_button(f"Download {res_p.name}.zip", core.results_zip(res_p), f"{res_p.name}.zip",
                           "application/zip", **WIDE)
        st.caption("Groups (Prism column order): " + " · ".join(info["groups"]))
        st.dataframe(pd.read_csv(res["summary"]), **WIDE, hide_index=True)

        feats = core.readouts(res["master"])
        if feats:
            import altair as alt

            feat = st.selectbox("Dot plot (one dot per animal)", feats, key="t4_feat")
            d = core.dot_plot_frame(res["master"], feat, info["groups"])
            dots = alt.Chart(d).mark_circle(size=90, opacity=0.85).encode(
                x=alt.X("group:N", sort=info["groups"], title=None), xOffset="jitter:Q",
                y=alt.Y("value:Q", title=feat, scale=alt.Scale(zero=False)),
                color=alt.Color("group:N", sort=info["groups"], legend=None),
                tooltip=["animal_id", "group", alt.Tooltip("value:Q", format=".3g")],
            ).transform_calculate(jitter="random() * 0.5 - 0.25")
            means = alt.Chart(d).mark_tick(color="white", thickness=2, size=40).encode(
                x=alt.X("group:N", sort=info["groups"]), y="mean(value):Q")
            st.altair_chart((dots + means).properties(height=360), **WIDE)

        with st.expander(f"Prism tables ({len(res['prism'])})", expanded=False):
            if res["prism"]:
                pick = st.selectbox("Table", res["prism"], format_func=lambda p: Path(p).stem, key="t4_prism")
                st.dataframe(pd.read_csv(pick), hide_index=True)
        if res["heatmap"] or res["correlations"] is not None:
            with st.expander("Inter-organ correlations", expanded=False):
                if res["heatmap"]:
                    st.image(str(res["heatmap"]), caption="Spearman, heart vs other organs (★ q < 0.05)", **WIDE)
                if res["correlations"] is not None:
                    top = res["correlations"]
                    top = top[top.stratum == "all"].dropna(subset=["spearman_rho"])
                    top = top.reindex(top.spearman_rho.abs().sort_values(ascending=False).index)
                    st.dataframe(top[["feature_ref", "feature_other", "n_animals", "spearman_rho", "spearman_q_bh"]]
                                 .head(15), hide_index=True, **WIDE)

# ================================================================== öneriler (#9): bir öneri yalnız burada onaylanabilir
with st.expander("Agent proposals (setting changes awaiting your approval)", expanded=False):
    from histoai import proposals as prop_store

    def _decide_cb(root: str, pid: str, ok: bool, shown: str) -> None:
        try:
            prop_store.decide(Path(root), pid, ok, run_id=prop_store.latest_run_id(Path(root)), shown=shown)
        except Exception:  # noqa: BLE001 - bozuk ya da değişmiş öneri onaylanamaz
            S["prop_error"] = pid

    if S.pop("prop_error", None):
        st.error("A proposal was invalid or changed after you saw it; it was not decided. Review it again.")
    if not P:
        st.info("Select a project folder first.")
    else:
        items = prop_store.list_proposals(P.root)
        from histoai.proposals.defaults import load_defaults

        try:  # kapı sonuçları (#10): imzalı proje varsayılanı dosyasının kaydı
            gate_log = {e.get("proposal_id"): e for e in load_defaults(P.root)["log"]}
        except Exception as e:  # noqa: BLE001 - bozuk/imzasız dosya: analiz de durur, burada uyarılır
            gate_log = {}
            st.error(str(getattr(e, "message", e)))
        if not items:
            st.caption("No proposals yet. The agent proposes with `histoai propose`; nothing changes until you approve.")
        for it in reversed(items):
            # ajanın yazdığı metin Markdown değil düz metin olarak gösterilir (enjeksiyon)
            st.text(f"{it.get('id')} | {it.get('stain')} | {it.get('status')}")
            st.json(it.get("diff"), expanded=True)
            st.text(f"Why: {it.get('rationale')}")
            if it.get("expected_effect"):
                st.text(f"Expected effect: {it['expected_effect']}")
            if it["status"] == prop_store.PENDING:
                a, r = st.columns(2)
                for col, ok, label in ((a, True, "Approve"), (r, False, "Reject")):
                    # özet çizim anında bağlanır: tıklamada dosya yeniden okunsa da kullanıcının gördüğüne bağlı kalır
                    col.button(label, key=f"prop_{label}_{it['id']}", on_click=_decide_cb,
                               args=(str(P.root), it["id"], ok, prop_store.shown_hash(it)), **WIDE)
            elif isinstance(it.get("decision"), dict):
                st.text(f"Decided {it['decision'].get('at')} | run {it['decision'].get('run_id') or '-'}")
                if it["status"] == prop_store.APPROVED:
                    st.caption(f"Approved. The agent can now run it as a candidate: `histoai proposal-run {it['id']}`.")
            if g := gate_log.get(it.get("id")):
                st.text(f"Gate: {g.get('decision')} ({', '.join(g.get('reasons') or [])}) | "
                        + ("now the project default" if g.get("applied") else "default unchanged"))
                if g.get("measurements"):
                    st.dataframe(g["measurements"], hide_index=True, **WIDE)
            st.divider()

# ================================================================== ROI sınıflandırıcı doğruluğu (#19)
with st.expander("ROI classifier accuracy (animal-wise cross-validation)", expanded=False):
    from histoai.roi_classifier import accuracy_from_memory

    if not P:
        st.info("Select a project folder first.")
    else:
        acc = accuracy_from_memory(P.crops_root)
        if acc["method"] != "classifier":
            st.info(f"Not enough labels yet: {acc['n_labels']} labels from {acc['n_animals']} animals. The rule-based "
                    "gate is used until there are enough approve/reject clicks from at least 2 animals.")
        else:
            st.metric("Accuracy (pooled over folds)", f"{acc['accuracy']:.1%}")
            st.write(f"{acc['n_labels']} labels, {acc['n_animals']} animals, {acc['n_folds']} folds. "
                     "No animal is in both the training and test part of a fold.")
            st.dataframe(pd.DataFrame(acc["folds"]).rename(columns={"accuracy": "fold accuracy", "n_test": "test tiles"}),
                         hide_index=True, **WIDE)
        if acc["n_unmapped"]:
            st.caption(f"{acc['n_unmapped']} labels could not be tied to an animal and were left out.")

# ================================================================== elle ölçmeye değer kesitler (#8)
with st.expander("Sections worth measuring by hand (suggested)", expanded=False):
    if not P:
        st.info("Select a project folder first.")
    else:
        from histoai.eval.suggest import SUGGEST_OUT, suggest_project

        sug_path = P.root / core.PROJECT_SUBDIRS["manual"] / SUGGEST_OUT
        if st.button("Suggest sections", key="sug_run", **WIDE):
            try:
                suggest_project(P.root)
            except Exception as e:  # noqa: BLE001 - analiz ya da tablo eksikse nedeni göster
                st.error(f"Could not suggest sections: {getattr(e, 'message', type(e).__name__)}")
        if sug_path.is_file():
            st.caption("About 70% look wrong (failed, empty or outlier), about 30% random. The agent only sees the "
                       "codes; real names are shown here.")
            st.dataframe(pd.read_csv(sug_path).drop(columns=["score"]), hide_index=True, **WIDE)

# ================================================================== eval raporu (#7): anonim kod -> ad eşleşmesi yalnız burada
with st.expander("Eval raporu (program elle ölçüme ne kadar yakın)", expanded=False):
    from histoai.eval.gate import FAILED, INSUFFICIENT, PASSED
    from histoai.eval.report import build_report

    if not P:
        st.info("Önce bir proje klasörü seçin.")
    else:
        rep = build_report(P.root)
        if rep["missing"]:
            st.info("Henüz eval sonucu yok. Çalıştırın: " + rep["missing"][0])
        else:
            # veriden gelen metin Markdown değil düz metin olarak gösterilir
            colors = {PASSED: "green", FAILED: "red", INSUFFICIENT: "orange"}
            if rep["gate_missing"]:
                st.caption("Kapı sonucu yok: yalnız elle ölçümle uyum gösteriliyor. "
                           "Yeni ayarı denemek için `histoai eval gate` çalıştırın.")
            elif rep["decision"]:
                st.text(f"Genel karar: {rep['decision']}")
            for m in rep["measurements"]:
                st.markdown(f":{colors.get(m['status'], 'gray')}[**{m['status'] or 'kapı yok'}**]")
                direction = {"over": "fazla", "under": "az", "none": "doğru"}[m["direction"]]
                st.text(f"{m['measurement']}: program ortalama {abs(m['bias']):.3g} {direction} ölçüyor; "
                        f"kesitlerin %95'inde fark {m['loa_low']:.3g} ile {m['loa_high']:.3g} arasında; "
                        f"ortalama yüzde hata %{m['percent_error']:.1f} ({m['n_sections']} kesit, {m['n_animals']} hayvan).")
                if m["explain"]:
                    st.text(m["explain"])
            import altair as alt

            ba = rep["bland_altman"]
            pick = st.selectbox("Bland-Altman grafiği (her nokta bir kesit; yatay: iki ölçümün ortalaması, "
                                "dikey: program eksi elle)", [m["measurement"] for m in rep["measurements"]],
                                key="rep_ba")
            d = ba[ba["measurement"] == pick]
            row = next(m for m in rep["measurements"] if m["measurement"] == pick)
            lines = pd.DataFrame({"y": [row["bias"], row["loa_low"], row["loa_high"]]}).dropna()
            pts = alt.Chart(d).mark_circle(size=70, opacity=0.8).encode(
                x=alt.X("mean:Q", title="ortalama", scale=alt.Scale(zero=False)), y=alt.Y("difference:Q", title="fark"),
                tooltip=["code", alt.Tooltip("mean:Q", format=".3g"), alt.Tooltip("difference:Q", format=".3g")])
            st.altair_chart((pts + alt.Chart(lines).mark_rule(strokeDash=[4, 4]).encode(y="y:Q")).properties(height=320),
                            **WIDE)
            st.text(f"En kötü {len(rep['worst'])} kesit (yüzde hataya göre):")
            st.dataframe(rep["worst"].rename(columns={"code": "kod", "measurement": "ölçüm", "manual": "elle",
                                                      "program": "program", "percent_error": "yüzde hata"}),
                         hide_index=True, **WIDE)
            with st.expander("Kod - gerçek ad eşleşmesi (ajana gitmez)"):
                st.dataframe(rep["names"][["code", "name"]].rename(columns={"code": "kod", "name": "ad"}),
                             hide_index=True, **WIDE)

st.sidebar.caption(f"python {sys.version.split()[0]}")
