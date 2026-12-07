"""
Banco de pruebas para una CNN - app Shiny para Python.

Ejecutar:
    shiny run --reload app.py

Dependencias:
    pip install shiny shinywidgets plotly pandas numpy anywidget

Estructura de datos esperada (carpeta data/ junto a este archivo):
    data/architectures.json
    data/<rutas relativas que aparecen en el JSON>   (imagenes y CSVs)
    data/datasets/fashion_mnist.png
    data/datasets/cifar10.png
"""
import json
from pathlib import Path

import base64
import mimetypes

import numpy as np
import pandas as pd
from datetime import datetime
from shiny import App, reactive, render, ui
from shinywidgets import output_widget, render_plotly
from my_conf import DB_FILE, KNOWN_ARCHS_FILE, MODELS_DIR, DEAD_AS_PERCENT, PRELOAD_EXTRA_LAYERS
from styles.css import COLOR_CURRENT, COLOR_DEAD, COLOR_GRAD, COLOR_LOSS, CSS, RESIZE_JS

from utils.grapher import build_loss_fig, build_steps_fig, y_range_for

import numpy as np

# (campo, dirección, tolerancia): -1 = mayor es mejor, +1 = menor es mejor.
# La tolerancia agrupa valores "casi iguales" para que el siguiente criterio pueda decidir.
CRITERIA = [
    ("val_accuracy", -1, 0.005),   # 1. accuracy de validación (±0.5 pp se considera igual)
    ("dead",         +1, 0.01),    # 2. fracción de canales muertos (±1 pp)
    ("cv_grad",      +1, 0.05),    # 3. estabilidad del gradiente (menor CV)
    ("val_loss",     +1, 0.0),     # 4. desempate final, sin tolerancia
]


# --------------------------------------------------------------------------
# Datos: JSON de corridas
# --------------------------------------------------------------------------
def load_db() -> dict:
    """Lee el JSON en cada llamada para ver corridas nuevas sin reiniciar la app."""
    if not DB_FILE.exists():
        return {}
    with open(DB_FILE, encoding="utf-8") as f:
        return json.load(f)


def load_known_archs() -> dict:
    """Lee el JSON de arquitecturas conocidas."""
    if not KNOWN_ARCHS_FILE.exists():
        return {}
    with open(KNOWN_ARCHS_FILE, encoding="utf-8") as f:
        return json.load(f)


def get_arch_data(arch: str) -> dict:
    """Devuelve la corrida de la arquitectura `arch` (su id) en architectures.json, o None."""
    arch_data = load_db().get(arch, {})
    return arch_data if arch_data else {}

def find_run(arch: str):
    """Devuelve la corrida de la arquitectura `arch` (su id) en architectures.json, o None."""
    runs = load_db().get(arch, {}).get("runs", [])
    return runs[0] if runs else None

def list_runs(arch_id):
    """run_ids disponibles de una arquitectura, en el orden del registry."""
    runs = load_db().get(arch_id, {}).get("runs", [])
    ids = []
    for r in runs:
        rid = r["meta"].get("run_index")
        if rid:
            ids.append(rid)
    return ids

def run_config(arch: str) -> dict:
    """
    Config fija de la arquitectura `arch` (su id):
      1. el `config` de su corrida en architectures.json, si existe;
      2. si no, lo que traiga su comando `train` en known_archs (--lr, --epochs, --samples, --seed).
    Las llaves que no se conozcan simplemente no aparecen.
    """
    run = find_run(arch)
    if run is not None:
        return dict(run.get("config", {}))

    for info in load_known_archs().values():
        if info.get("id") == arch:
            toks = info.get("commands", {}).get("train", "").split()
            args = {t[2:]: toks[i + 1] for i, t in enumerate(toks[:-1]) if t.startswith("--")}
            names = {"lr": "learning_rate", "epochs": "n_epochs", "samples": "samples", "seed": "seed"}
            return {names[k]: v for k, v in args.items() if k in names}
    return {}


def read_run_data(run: dict, n_epochs: int) -> dict:
    """
    Carga los 3 CSV de una corrida y valida sus dimensiones.

    Las capas son TODAS las columnas salvo `epoch`, en el orden del archivo. Se usan por
    posicion (no por nombre), asi que dead y grad pueden llamarse distinto
    (p. ej. `blocks.0.body.1` vs `blocks.0.body.0`). El loss puede traer `accuracy`.
    """
    res = run["results"]
    loss_df = pd.read_csv(MODELS_DIR / res["loss_history_file"])
    dead_df = pd.read_csv(MODELS_DIR / res["dead_history_file"])
    grad_df = pd.read_csv(MODELS_DIR / res["gradient_history_file"])
    lr_df = pd.read_csv(MODELS_DIR / res["learning_rate_history_file"])

    dead_names = [c for c in dead_df.columns if c != "epoch"]
    grad_names = [c for c in grad_df.columns if c != "epoch"]

    loss = loss_df["loss"].to_numpy(dtype=float)
    acc = loss_df["accuracy"].to_numpy(dtype=float) if "accuracy" in loss_df.columns else None
    dead = dead_df[dead_names].to_numpy(dtype=float)
    grad = grad_df[grad_names].to_numpy(dtype=float)
    if DEAD_AS_PERCENT:
        dead = dead * 100.0

    # --- learning rate  ---
    lr, lr_names = None, []
    lr_names = [c for c in lr_df.columns if c != "epoch"]
    lr = lr_df[lr_names].to_numpy(dtype=float)
    if lr.shape[0] != n_epochs:
        raise ValueError(f"lr_history tiene {lr.shape[0]} filas y se esperaban {n_epochs}")

    n_layers = len(dead_names)
    if len(grad_names) != n_layers:
        raise ValueError(f"dead tiene {n_layers} capas y grad {len(grad_names)}; deben ser iguales")
    if len(loss) != n_epochs:
        raise ValueError(f"loss tiene {len(loss)} filas y se esperaban {n_epochs}")
    if dead.shape != (n_epochs, n_layers):
        raise ValueError(f"death_neurons tiene forma {dead.shape}, se esperaba {(n_epochs, n_layers)}")
    if grad.shape != (n_epochs, n_layers):
        raise ValueError(f"gradient tiene forma {grad.shape}, se esperaba {(n_epochs, n_layers)}")

    return {
        "E": n_epochs,
        "L": n_layers,
        "loss": loss,
        "acc": acc,
        "dead": dead,
        "grad": grad,
        "dead_names": dead_names,
        "grad_names": grad_names,
        "lr": lr,
        "lr_names": lr_names,
    }


def grad_cv(grad):
    """Coeficiente de variación de la norma global del gradiente a lo largo
    de las épocas: CV = sigma / |mu|.  grad: array (E, L) (epoca x capa)."""
    if grad is None:
        return None
    g = np.asarray(grad, dtype=float)
    g = np.sqrt((g.reshape(g.shape[0], -1) ** 2).sum(axis=1))   # norma global por época
    mu = abs(g.mean())
    return float(g.std() / mu) if mu > 0 else None


def _key(c):
    key = []
    for field, sign, tol in CRITERIA:
        v = c.get(field)
        if v is None:
            key.append(float("inf"))          # sin dato = peor en ese criterio
            continue
        if tol:
            v = round(v / tol)
        key.append(sign * v)
    return tuple(key)

def rank(candidates):
    """Ordena de mejor a peor. Se omiten los que no tienen val_accuracy."""
    valid = [c for c in candidates if c.get("val_accuracy") is not None]
    return sorted(valid, key=_key)

def best(candidates):
    r = rank(candidates)
    if not r:
        raise ValueError("sin candidatos válidos")
    return r[0]
def run_training(arch: str, config: dict):
    """
    PLACEHOLDER: conecta aqui tu script o tu API.

    Debe:
      1. entrenar `arch` con `config`,
      2. guardar los 3 CSV anchos (loss, death_neurons, gradient) bajo data/,
      3. registrar la corrida en data/architectures.json (lista `runs` de `arch`),
      4. devolver ese diccionario de corrida: {"config": {...}, "results": {...}}.

    Devuelve None mientras no este implementado.
    """
    # Opcion A (script):
    #   import subprocess
    #   subprocess.run(["python", "train.py", "--arch", arch, "--config", json.dumps(config)], check=True)
    # Opcion B (API):
    #   import requests
    #   requests.post(URL, json={"arch": arch, **config}, timeout=3600).raise_for_status()
    # En ambos casos, al final:
    #   return find_run(arch, config)
    return None

# --------------------------------------------------------------------------
# UI helpers
# --------------------------------------------------------------------------
def _fmt_datetime(v) -> str:
    """'2026-12-03T17:37:56' -> '2026-12-03 at 17:37:56'"""
    try:
        return datetime.fromisoformat(str(v)).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return str(v).replace("T", " ")


# Orden de importancia: primero qué tan bien generaliza, luego el mejor punto,
# luego costo/tamaño y al final diagnósticos y fecha.
METRICS_ORDER = [
    "val_accuracy", "val_loss",
    "best_val_accuracy", "best_val_loss", "best_epoch",
    "generalization_gap",
    "final_train_accuracy",
    "params_total", "wall_time_sec", "sec_per_epoch", "device",
    "dead_zero_fraction_mean", "grad_norm_global_mean",
    "computed_at",
]

# Ya se ven en la UI, así que no se repiten aquí
METRICS_HIDE = {
    "final_train_loss",      # es el último punto de la gráfica y el valor de Loss status
    "final_lr",              # ya está en la config (learning_rate)
    "grad_norm_global_max",  # es el pico de la gráfica de gradiente
}

METRIC_FMT = {
    "final_train_accuracy": "{:.4f}",
    "val_loss": "{:.4f}", "val_accuracy": "{:.4f}",
    "best_epoch": "{:d}", "best_val_loss": "{:.4f}", "best_val_accuracy": "{:.4f}",
    "generalization_gap": "{:.4f}",
    "wall_time_sec": "{:.1f} s", "sec_per_epoch": "{:.2f} s",
    "params_total": "{:,}",
    "grad_norm_global_mean": "{:.2e}",
    "dead_zero_fraction_mean": "{:.1%}",
    "computed_at": _fmt_datetime,
}


def fmt_metric(key, value) -> str:
    """Formatea un valor de run["metrics"]; sin formato (o si falla) se muestra tal cual."""
    f = METRIC_FMT.get(key)
    try:
        if callable(f):
            return f(value)
        if f:
            return f.format(value)
    except (ValueError, TypeError):
        pass
    return str(value)



def radio_row(input_id: str, label: str, choices: list, selected: str):
    """campo : (•) a ( ) b ( ) c   -> todo en una sola linea."""
    return ui.div(
        ui.span(label, class_="cfg-label"),
        ui.input_radio_buttons(input_id, None, choices=choices, selected=selected, inline=True),
        class_="cfg-row",
    )

def fixed_row(label: str):
    """campo : valor   (solo lectura; el valor sale del config de la corrida)."""
    return ui.div(
        ui.span(label, class_="cfg-label"),
        ui.output_text(f"cfg_{label}", inline=True),
        class_="cfg-row fixed-val",
    )


# ---------------------------------------------------------------- helpers
def find_run_by_id(arch_id: str, run_id: str):
    """Corrida de la arquitectura cuyo run_id coincide.
    Busca run["run_id"] o, si no existe, el run_id dentro de los nombres de archivo de results
    (p. ej. 'run_001_loss_history.csv'). Si tu JSON guarda el id de otra forma, cambia solo esto."""
    for run in load_db().get(arch_id, {}).get("runs", []):
        if run.get("meta").get("run_index") == run_id:
            return run
        if any(run_id in str(p) for p in run.get("results", {}).values()):
            return run
    return None


def _img_uri(arch_id: str):
    """Imagen de la arquitectura como data URI (evita registrar un output por fila)."""
    f = load_db().get(arch_id, {}).get("svg_file")
    p = (MODELS_DIR / f) if f else None
    if p is None or not p.exists():
        return None
    mime = mimetypes.guess_type(p.name)[0] or "image/svg+xml"
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()


def _make_fig(kind: str, d: dict):
    """Gráfica completa (todos los pasos dibujados) según el tipo."""
    E, L = d["E"], d["L"]
    if kind == "loss":
        fig = build_loss_fig(E, d["loss"], E, d["acc"])
    elif kind == "grad":
        fig = build_steps_fig(
            E, L, d["grad"][:, ::-1].reshape(-1), E * L, COLOR_GRAD, "norma del gradiente",
            log_y=True, names=d["grad_names"], fmt="{:.3e}",
        )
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


def _card_left(kind: str, d: dict):
    """Título + valor final, como en las tarjetas azul y naranja."""
    E, L = d["E"], d["L"]
    if kind == "loss":
        title, tag = "Loss status", f"época {E}"
        body = ui.div(f"{d['loss'][-1]:.4f}", class_="valbox")
    elif kind == "grad":
        man, exp = f"{d['grad'][-1, 0]:.1e}".split("e")
        title, tag = "Grad status", f"capa 1 · época {E}"
        body = ui.div(ui.div(man, class_="valbox small"), ui.span("×10"),
                      ui.div(exp, class_="valbox small"), class_="sci-row")
    else:
        v = d["dead"][-1, -1]
        title, tag = "Death neuron status", f"capa {L} · época {E}"
        body = ui.div(f"{v:.1f}%" if DEAD_AS_PERCENT else f"{v:.4f}", class_="valbox")
    return ui.div(ui.div(title, class_="card-title"), body, ui.div(tag, class_="tag"), class_="card-left")


def _log_cells(m: dict):
    keys = [k for k in METRICS_ORDER if k in m]
    keys += [k for k in m if k not in METRICS_ORDER and k not in METRICS_HIDE]
    cells = []
    for k in keys:
        cells += [ui.span(k, class_="cfg-label"), ui.span(fmt_metric(k, m[k]), class_="fixed-val")]
    return cells


def _row(i: int, kind: str, e: dict):
    d = e["data"]
    img = ui.tags.img(src=e["img"]) if e["img"] else ui.div("sin imagen", class_="tag")
    left = ui.div(ui.div(e["name"], class_="card-title"), img, class_="card purple cmp-img")

    if d is None:   # error: se muestra el motivo y no se dibuja nada
        center = ui.div(ui.div(e["error"], class_="tag"), class_=f"card cmp-plot c-{kind}")
        log = ui.div(ui.div(f"Run log · {e['run_id']}", class_="card-title"), class_="card green cmp-log")
    else:
        center = ui.div(
            _card_left(kind, d),
            ui.div(output_widget(f"cmp_plot_{i}", width="100%", height=f"{PLOT_H}px"), class_="card-plot"),
            class_=f"card cmp-plot c-{kind}",
        )
        m = (e["run"] or {}).get("metrics", {})
        body = ui.div(*_log_cells(m), class_="cfg-rows metrics-grid") if m else ui.div("sin métricas", class_="tag")
        log = ui.div(
            ui.div(f"Run log · {e['run_id']}", class_="card-title"),
            ui.div(body, class_="metrics-scroll"),
            class_="card green cmp-log",
        )
    return ui.div(left, center, log, class_="cmp-row")
