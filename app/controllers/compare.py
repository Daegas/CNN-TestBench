"""Controlador de Compare: estado, efectos y gráficas."""
import re

import plotly.graph_objects as go
from shiny import reactive, render, ui
from shinywidgets import render_plotly


from my_conf import DEAD_AS_PERCENT
from styles.css import COLOR_DEAD, COLOR_GRAD
from utils.grapher import build_loss_fig, build_steps_fig, build_lr_fig
from helpers.data_helpers import find_run_by_id, _img_uri, load_known_archs, read_run_data , best, rank, grad_cv
from views.compare import row_ui, PLOT_H

MAX_ROWS = 4   # debe coincidir con los cmp_plot_N de abajo


def make_fig(kind: str, d: dict):
    E, L = d["E"], d["L"]
    if kind == "loss":
        fig = build_loss_fig(E, d["loss"], E, d["acc"])
    elif kind == "grad":
        fig = build_steps_fig(
            E, L, d["grad"][:, ::-1].reshape(-1), E * L, COLOR_GRAD, "norma del gradiente",
            log_y=True, names=d["grad_names"], fmt="{:.3e}",
        )
    elif kind == "lr":
        fig = build_lr_fig(E, d["lr"], E, d["lr_names"])
    else:
        fig = build_steps_fig(
            E, L, d["dead"].reshape(-1), E * L, COLOR_DEAD,
            "neuronas muertas (%)" if DEAD_AS_PERCENT else "fracción de neuronas muertas",
            log_y=False, names=d["dead_names"],
            fixed_range=[0, 105] if DEAD_AS_PERCENT else [0, 1.05],
            fmt="{:.1f}%" if DEAD_AS_PERCENT else "{:.4f}", forward=True,
        )
    fig.update_layout(height=PLOT_H)
    return fig


def compare_server(input, output, session):
    entries = reactive.Value([])

    @reactive.effect
    @reactive.event(input.cmp_go)
    def _compare():
        run_id = (input.cmp_run() or "").strip() or "run_001"
        tokens = [t for t in re.split(r"[,\s]+", (input.cmp_archs() or "").strip()) if t]
        if not tokens:
            ui.notification_show("Escribe al menos un known arch.", type="warning")
            return
        if len(tokens) > MAX_ROWS:
            ui.notification_show(f"Máximo {MAX_ROWS} arquitecturas; se usan las primeras.", type="warning")

        known = load_known_archs()["known_archs"]
        by_id = {v["id"]: k for k, v in known.items()}
        out = []
        for t in tokens[:MAX_ROWS]:
            name = t if t in known else by_id.get(t)
            if name is None:
                out.append({"name": t, "run_id": run_id, "run": None, "data": None, "img": None,
                            "error": "arquitectura no conocida"})
                continue
            arch_id = known[name]["id"]
            run = find_run_by_id(arch_id, run_id)
            e = {"name": name, "run_id": run_id, "run": run, "data": None,
                 "img": _img_uri(arch_id), "error": None}
            if run is None:
                e["error"] = f"no hay {run_id} para {name}"
            else:
                try:
                    e["data"] = read_run_data(run, int(run["config"]["n_epochs"]))
                except Exception as exc:  # noqa: BLE001
                    e["error"] = f"no se pudo leer: {exc}"
            out.append(e)

        # candidatos para best(): solo filas con corrida y métricas válidas
        cands = []
        for i, e in enumerate(out):
            m = (e["run"] or {}).get("metrics", {})
            if e["data"] is not None:
                acc = m.get("val_accuracy")
                loss = m.get("val_loss")
                if acc is None or loss is None:
                    print(f"ignoro {e['name']} (run_id={run_id}) para best(): val_accuracy={acc}, val_loss={loss}")
                cands.append({
                    "id": i,
                    "val_accuracy": m.get("val_accuracy"),
                    "val_loss":     m.get("val_loss"),
                    "dead":         m.get("dead_zero_fraction_mean"),
                    "cv_grad":      grad_cv(e["data"]["grad"]),
                })

        winner_id = None
        try:
            if len(cands) > 1:            # con una sola fila no hay nada que comparar
                winner_id = best(cands)["id"]
        except ValueError:                # ningún candidato con métricas válidas
            pass
        for i, e in enumerate(out):
            e["best"] = (i == winner_id)

        # ranking: val_accuracy (mayor) y val_loss (menor) como desempate
        order = {c["id"]: pos for pos, c in enumerate(rank(cands), start=1)}
        if len(order) < 2:        # con una sola fila no hay nada que ordenar
            order = {}
        for i, e in enumerate(out):
            e["rank"] = order.get(i)     # None si no compite (error o sin métricas)


        entries.set(out)

    @render.ui
    def cmp_rows():
        kind = input.cmp_type()
        return ui.div(*[row_ui(i, kind, e) for i, e in enumerate(entries())])

    def _fig_for(i):
        es = entries()
        if i >= len(es) or es[i]["data"] is None:
            return go.Figure()
        return make_fig(input.cmp_type(), es[i]["data"])

    @render_plotly
    def cmp_plot_0():
        return _fig_for(0)

    @render_plotly
    def cmp_plot_1():
        return _fig_for(1)

    @render_plotly
    def cmp_plot_2():
        return _fig_for(2)

    @render_plotly
    def cmp_plot_3():
        return _fig_for(3)