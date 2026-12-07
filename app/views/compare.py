"""Vista Compare: solo UI, sin lógica reactiva."""
from shiny import ui
from shinywidgets import output_widget

from my_conf import DEAD_AS_PERCENT
from helpers.data_helpers import fmt_metric, METRICS_ORDER, METRICS_HIDE  
from styles.compare import CMP_CSS, CMP_SAVE_JS

PLOT_H = 320
TYPES = {"loss": "Loss", "grad": "Gradiente", "neurons": "Neuronas muertas", "lr": "Learning rate"}
RANK_ICONS = {1: "1️⃣", 2: "2️⃣", 3: "3️⃣", 4: "4️⃣"}

CDN_H2I = "https://cdn.jsdelivr.net/npm/html-to-image@1.11.11/dist/html-to-image.js"

def save_buttons():
    def b(label, mode):
        return ui.tags.button(label, type="button",
                              class_="btn btn-sm btn-outline-secondary",
                              onclick=f"cmpSave('{mode}', 700)")
    return ui.div(
        b("🏗️ Arquitectura", "arch"),
        b("📈 Gráficas", "plot"),
        b("📋 Log", "log"),
        # b("🏗️ Arq + gráficas", "arch_plot"),
        # b("📈 Gráficas + log", "plot_log"),
        b("🗂️ Todo", "all"),
        class_="cmp-save",
    )

def compare_ui():
    return ui.div(
        ui.div(
            ui.div("Compare metrics", class_="card-title"),
            ui.input_text("cmp_archs", "Known archs (separados por coma)",
                          placeholder="AS_full_trad_relu, AS_full_resid_relu", width="420px"),
            ui.input_text("cmp_run", "run_id", value="run_001", width="140px"),
            ui.input_radio_buttons("cmp_type", "Tipo", choices=TYPES, selected="loss", inline=True),
            ui.input_action_button("cmp_go", "Compare", class_="btn-primary"),
            save_buttons(),
            class_="card cmp-form",
        ),
        ui.tags.script(src=CDN_H2I),
        ui.tags.script(CMP_SAVE_JS),
        ui.output_ui("cmp_rows"),
        class_="cmp-view",
    )


def card_left(kind: str, d: dict):
    E, L = d["E"], d["L"]
    if kind == "loss":
        title, tag = "Loss status", f"época {E}"
        body = ui.div(f"{d['loss'][-1]:.4f}", class_="valbox")
    elif kind == "grad":
        man, exp = f"{d['grad'][-1, 0]:.1e}".split("e")
        title, tag = "Grad status", f"capa 1 · época {E}"
        body = ui.div(ui.div(man, class_="valbox small"), ui.span("×10"),
                      ui.div(exp, class_="valbox small"), class_="sci-row")
    elif kind == "lr":
        title, tag = "Learning rate", f"época {E}"
        body = ui.div()
    else:
        v = d["dead"][-1, -1]
        title, tag = "Death neuron status", f"capa {L} · época {E}"
        body = ui.div(f"{v:.1f}%" if DEAD_AS_PERCENT else f"{v:.4f}", class_="valbox")
    return ui.div(ui.div(title, class_="card-title"), body, ui.div(tag, class_="tag"), class_="card-left")


def log_cells(m: dict):
    keys = [k for k in METRICS_ORDER if k in m]
    keys += [k for k in m if k not in METRICS_ORDER and k not in METRICS_HIDE]
    cells = []
    for k in keys:
        cells += [ui.span(k, class_="cfg-label"), ui.span(fmt_metric(k, m[k]), class_="fixed-val")]
    return cells


def row_ui(i: int, kind: str, e: dict):
    d = e["data"]
    img = ui.tags.img(src=e["img"]) if e["img"] else ui.div("sin imagen", class_="tag")
    r = e.get("rank")
    icon = RANK_ICONS.get(r, f"{r}." if r else "")
    title = f"{icon} {e['name']}" if icon else e["name"]
    left = ui.div(ui.div(title, class_="card-title"), img, class_="card purple cmp-img")

    if d is None:
        center = ui.div(ui.div(e["error"], class_="tag"), class_=f"card cmp-plot c-{kind}")
        log = ui.div(ui.div(f"Run log · {e['run_id']}", class_="card-title"), class_="card green cmp-log")
    else:
        center = ui.div(
            card_left(kind, d),
            ui.div(output_widget(f"cmp_plot_{i}", width="100%", height=f"{PLOT_H}px"), class_="card-plot"),
            class_=f"card cmp-plot c-{kind}",
        )
        m = (e["run"] or {}).get("metrics", {})
        body = ui.div(*log_cells(m), class_="cfg-rows metrics-grid") if m else ui.div("sin métricas", class_="tag")
        log = ui.div(
            ui.div(f"Run log · {e['run_id']}", class_="card-title"),
            ui.div(body, class_="metrics-scroll"),
            class_="card green cmp-log",
        )
    return ui.div(left, center, log, class_="cmp-row cmp-best" if e.get("rank") == 1 else "cmp-row")