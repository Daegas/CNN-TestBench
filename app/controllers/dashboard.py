"""Controlador de Compare: estado, efectos y gráficas."""
import re

import plotly.graph_objects as go
from shiny import reactive, render, ui
from shinywidgets import render_plotly

from my_conf import DEAD_AS_PERCENT, DEFAULT_N_EPOCHS, DEFAULT_N_LAYERS, MODELS_DIR, PRELOAD_EXTRA_LAYERS, DATASETS, DATA_DIR
from styles.css import COLOR_DEAD, COLOR_GRAD

from utils.grapher import build_loss_fig, build_steps_fig, build_lr_fig
from helpers.data_helpers import find_run_by_id, _img_uri, load_known_archs, read_run_data, run_config, find_run, METRICS_ORDER, METRICS_HIDE, fixed_row, fmt_metric, load_db, list_runs
from views.compare import row_ui, PLOT_H
from views.dashboard import hyper_block, metrics_block, PLOT_H_GREEN
# --------------------------------------------------------------------------
# Server
# --------------------------------------------------------------------------
def dashboard_server(input, output, session):
    run_data = reactive.Value(None)  # corrida cargada (dict) o None
    step = reactive.Value(0)         # pasos ya recorridos (0 .. E*L)
    playing = reactive.Value(False)

    # ---- arch data ----
    @reactive.calc
    def full_arch_cfg() -> dict:
        """Config fija de la arquitectura elegida (sale de su corrida)."""
        arch = input.arch()
        return get_arch_data(arch)
    
    # ---- dimensiones segun la configuracion elegida ----
    @reactive.calc
    def cfg() -> dict:
        """Config fija de la arquitectura elegida (sale de su corrida)."""
        return selected_run()["config"] if selected_run() else {}
    
    
    @reactive.calc
    def L():
        """Puntos por epoca: las columnas del CSV si ya hay corrida; si no, n_layers + stem."""
        d = run_data()
        if d is not None:
            return d["L"]
        return int(cfg().get("n_layers", DEFAULT_N_LAYERS)) + PRELOAD_EXTRA_LAYERS

    @reactive.calc
    def E():
        return int(cfg().get("n_epochs", DEFAULT_N_EPOCHS))

    # ---- config mostrada en la UI (solo lectura) ----
    def _cfg_text(key):
        v = cfg().get(key)
        return "—" if v is None else str(v)

    
    def get_layers():
        v = full_arch_cfg().get("metrics", {}).get("n_layers")
        return "—" if v is None else str(v)

    @render.text
    def cfg_samples():
        return _cfg_text("samples")

    @render.text
    def cfg_n_layers():
        return get_layers()

    @render.text
    def cfg_n_epochs():
        return _cfg_text("n_epochs")

    @render.text
    def cfg_seed():
        return _cfg_text("seed")

    @render.text
    def cfg_learning_rate():
        return _cfg_text("learning_rate")

    @render.text
    def cfg_dataset():
        return _cfg_text("dataset")
    
    def ensure_loaded(force=False) -> bool:
        """
        Deja en run_data la corrida (arquitectura + run) elegida.
        force=True: recarga siempre (Play). force=False: reutiliza lo cargado
        solo si coincide con la arquitectura y el run actuales.
        """
        arch = input.arch()
        if not arch:
            ui.notification_show("Elige una arquitectura.", type="warning")
            return False

        loaded = run_data.get()
        if (not force and loaded is not None
                and loaded.get("arch") == arch and loaded.get("run") == rid()):
            return True

        run = selected_run()
        if run is None:
            ui.notification_show("No hay una corrida con esta configuración.",
                                type="warning", duration=8)
            return False

        try:
            data = read_run_data(run, E())
        except Exception as exc:  # noqa: BLE001
            ui.notification_show(f"No se pudieron leer los resultados: {exc}",
                                type="error", duration=10)
            return False

        data["arch"] = arch
        data["run"] = rid()
        run_data.set(data)
        return True
    
    # ---- datos validos para la configuracion actual (evita desfases al cambiar parametros) ----
    @reactive.calc
    def data():
        d = run_data()
        if d is None:
            return None
        if d["E"] != E() or d.get("arch") != input.arch() or d.get("run") != rid():
            print("DBG", input.arch(), rid(), selected_run() is not None, d.get("arch"), d.get("run"), d["E"], E())
            return None
        return d

    @reactive.calc
    def position():
        """(epoca, capa) del ultimo punto dibujado, o None si aun no hay pasos."""
        s, l = step(), L()
        if s == 0:
            return None
        return (s - 1) // l + 1, l - (s - 1) % l

    # ---- reinicio al cambiar la configuracion ----
    @reactive.effect
    def _on_arch_change():
        arch = input.arch()          # esta lectura es la dependencia
        with reactive.isolate():     # lo de abajo no crea dependencias nuevas
            print(f"[info] reset arch={arch!r}")
            playing.set(False)
            step.set(0)
            run_data.set(None)

    # ---- controles ----
    @reactive.effect
    @reactive.event(input.reset)
    def _reset():
        playing.set(False)
        step.set(0)
        run_data.set(None)

    @reactive.effect
    @reactive.event(input.prev)
    def _prev():
        playing.set(False)
        step.set(max(0, step.get() - 1))

    @reactive.effect
    @reactive.event(input.next)
    def _next():
        playing.set(False)
        if not ensure_loaded():
            return
        step.set(min(step.get() + 1, E() * L()))

    @reactive.effect
    @reactive.event(input.pause)
    def _pause():
        playing.set(False)

    @reactive.effect
    @reactive.event(input.play)
    def _play():
        print(f"[info] play pressed, speed={input.speed()}")
        if not ensure_loaded(force=True):
            return
        total = E() * L()
        if step.get() >= total:  # ya habia terminado: vuelve a empezar
            step.set(0)
        if input.speed() == 0:   # velocidad 0: todo de golpe
            step.set(total)
            playing.set(False)
        else:
            playing.set(True)

    @reactive.effect
    def _tick():
        if not playing():
            return
        speed = input.speed()
        reactive.invalidate_later(max(speed, 0.02))
        with reactive.isolate():
            total = E() * L()
            if speed == 0:  # se movio el slider a 0 en pleno play: salta al final
                step.set(total)
                playing.set(False)
                return
            s = step.get()
            if s >= total:
                playing.set(False)
                return
            step.set(s + 1)
            if s + 1 >= total:
                playing.set(False)

    # ---- imagenes ----
    @render.image
    def arch_img():
        f = load_db().get(input.arch(), {}).get("svg_file")
        if not f or not (MODELS_DIR / f).exists():
            return None
        return {"src": str(MODELS_DIR / f), "height": "100%"}

    @render.image
    def ds_img():
        f = DATASETS[input.dataset()]["img"]
        if not (DATA_DIR / f).exists():
            return None
        return {"src": str(DATA_DIR / f), "height": "96px"}

    @render.text
    def ds_size():
        return f"Size: {DATASETS[input.dataset()]['size']}"

    # ---- progreso ----
    @render.ui
    def progress_ui():
        s, total = step(), E() * L()
        p = position()
        txt = "Listo para iniciar" if p is None else f"Época {p[0]}/{E()} · Capa {p[1]}/{L()}"
        pct = 100 * s / total if total else 0
        return ui.div(
            ui.div(txt, class_="pos-text"),
            ui.div(ui.div(class_="bar-fill", style=f"width:{pct:.1f}%"), class_="bar"),
            ui.div(f"paso {s}/{total}", class_="pos-sub"),
        )

    # ---- metricas de la corrida (run["metrics"]) ----
    @reactive.calc
    def metrics() -> dict:
        run_data()  # se refresca también cuando Play carga o entrena una corrida
        run = selected_run()
        return (run or {}).get("metrics", {})

    @render.ui
    def metrics_ui():
        m = metrics()
        if not m:
            return ui.div("sin métricas para esta corrida", class_="card-subtitle")
        keys = [k for k in METRICS_ORDER if k in m]
        keys += [k for k in m if k not in METRICS_ORDER and k not in METRICS_HIDE]  # métricas nuevas, al final
        cells = []
        for k in keys:
            cells += [ui.span(k, class_="cfg-label"), ui.span(fmt_metric(k, m[k]), class_="fixed-val")]
        return ui.div(*cells, class_="cfg-rows metrics-grid")


    # ---- valores actuales ----
    @reactive.calc
    def cur_dead():
        d, p = data(), position()
        if d is None or p is None:
            return None
        return d["dead"][p[0] - 1, p[1] - 1]

    @reactive.calc
    def cur_grad():
        d, p = data(), position()
        if d is None or p is None:
            return None
        return d["grad"][p[0] - 1, p[1] - 1]

    @reactive.calc
    def cur_loss():
        """(valor, epoca) de la ultima epoca completada, o None."""
        d = data()
        done = step() // L()
        if d is None or done < 1:
            return None
        return d["loss"][done - 1], done

    @render.text
    def loss_val():
        c = cur_loss()
        return "—" if c is None else f"{c[0]:.4f}"

    @render.text
    def loss_tag():
        c = cur_loss()
        return "" if c is None else f"época {c[1]}"

    def _layer_tag():
        p = position()
        return "" if p is None else f"capa {p[1]} · época {p[0]}"

    @render.text
    def dead_val():
        v = cur_dead()
        if v is None:
            return "—"
        return f"{v:.1f}%" if DEAD_AS_PERCENT else f"{v:.4f}"

    @render.text
    def dead_tag():
        return _layer_tag()

    @render.text
    def grad_man():
        v = cur_grad()
        return "—" if v is None else f"{v:.1e}".split("e")[0]

    @render.text
    def grad_exp():
        v = cur_grad()
        return "—" if v is None else f"{v:.1e}".split("e")[1]

    @render.text
    def grad_tag():
        return _layer_tag()

    # ---- graficas ----
    @render_plotly
    def loss_plot():
        d = data()
        fig = build_loss_fig(
            E(),
            None if d is None else d["loss"],
            step() // L(),
            None if d is None else d["acc"],
        )
        fig.update_layout(height=PLOT_H_GREEN)
        return fig

    @render_plotly
    def dead_plot():
        d = data()
        flat = None if d is None else d["dead"].reshape(-1)   # época -> capas 1..n
        return build_steps_fig(
            E(), L(), flat, step(), COLOR_DEAD,
            "neuronas muertas (%)" if DEAD_AS_PERCENT else "fracción de neuronas muertas",
            log_y=False,
            names=None if d is None else d["dead_names"],
            fixed_range=[0, 105] if DEAD_AS_PERCENT else [0, 1.05],
            fmt="{:.1f}%" if DEAD_AS_PERCENT else "{:.4f}",
            forward=True,
        )

    @reactive.calc
    def dead_position():
        """(época, capa) del último punto de neuronas muertas, en orden 1 -> n."""
        s, l = step(), L()
        if s == 0:
            return None
        return (s - 1) // l + 1, (s - 1) % l + 1

    @reactive.calc
    def cur_dead():
        d, p = data(), dead_position()
        if d is None or p is None:
            return None
        return d["dead"][p[0] - 1, p[1] - 1]

    @render.text
    def dead_tag():
        p = dead_position()
        return "" if p is None else f"capa {p[1]} · época {p[0]}"

    @render_plotly
    def grad_plot():
        d = data()
        flat = None if d is None else d["grad"][:, ::-1].reshape(-1)
        return build_steps_fig(
            E(), L(), flat, step(), COLOR_GRAD, "norma del gradiente",
            log_y=True,
            names=None if d is None else d["grad_names"],
            fmt="{:.3e}",
        )
    
    @render.ui
    def side_panel():
        # con la corrida cargada (Play) -> métricas; al cambiar de arquitectura se reinicia -> hiperparámetros
        return metrics_block() if data() is not None else hyper_block()

    @render_plotly
    def lr_plot():
        d = data()
        fig = build_lr_fig(
            E(),
            None if d is None else d["lr"],
            step() // L(),                                  # un punto por época completada, como el loss
            None if d is None else d["lr_names"],
        )
        fig.update_layout(height=PLOT_H_GREEN)
        return fig
    @reactive.calc
    def run_ids():
        return list_runs(input.arch())

    @reactive.calc
    def rid():
        ids = run_ids()
        cur = input.run()
        return cur if cur in ids else (ids[0] if ids else None)   # evita un run viejo tras cambiar de arch

    @reactive.calc
    def selected_run():
        return find_run_by_id(input.arch(), rid()) if rid() else None

    @reactive.effect
    @reactive.event(input.arch)
    def _fill_runs():
        ids = run_ids()
        ui.update_select("run", choices=ids, selected=ids[0] if ids else None)

    @render.text
    def side_title():
        return "Run metrics" if data() is not None else "Hyperparameters"