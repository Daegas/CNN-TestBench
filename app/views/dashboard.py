from shiny import App, render, reactive, ui
from shinywidgets import output_widget, render_plotly
from my_conf import DATASETS, DATA_DIR, PRELOAD_EXTRA_LAYERS, DEAD_AS_PERCENT, PLOT_H_GREEN
from styles.css import COLOR_CURRENT, COLOR_DEAD, COLOR_GRAD, COLOR_LOSS, CSS
from helpers.data_helpers import (
    load_db, load_known_archs, find_run, run_config, read_run_data,
    fmt_metric, METRICS_ORDER, METRICS_HIDE, fixed_row
)
_known_archs = load_known_archs()["known_archs"]
ARCH_CHOICES = {info["id"]: name for name, info in _known_archs.items()}

def hyper_block():
    return ui.TagList(
        ui.div(
            ui.div(
                fixed_row("samples"), fixed_row("n_epochs"), fixed_row("seed"),
                fixed_row("learning_rate"), fixed_row("dataset"),
                class_="cfg-rows",
            ),
            ui.div(
                ui.div(ui.output_image("ds_img", width="90px", height="90px"), class_="ds-img"),
                ui.output_text("ds_size"),
                class_="ds-side",
            ),
            class_="card cfg-col",
        ),
    )


def metrics_block():
    return ui.TagList(
        ui.div(ui.output_ui("metrics_ui"), class_="card metrics-card"),
    )


dashboard_ui = ui.div(
    ui.div(
        # ---------------- izquierda: arch + play + imagen + config ----------------
        ui.div(
            ui.div("Architecture", class_="card-title"),
            ui.input_selectize("arch", "", choices=ARCH_CHOICES, width="100%"),
            ui.input_action_button("play", "▶▶ Play", class_="btn-primary"),
            ui.div(ui.output_image("arch_img", width="100%", height="auto"), class_="img-box"),
            ui.div(
                ui.div(ui.output_text("side_title", inline=True), class_="card-title"),
                ui.input_select("run", None, choices=[], width="120px"),
                class_="side-head",
            ),
            ui.div(ui.output_ui("side_panel"), class_="side-slot"),
            # El server lee input.speed() en Play. Si el input no existe, Play no hace nada.
            # Va oculto con valor 0, que es "todo de golpe".
            ui.div(
                ui.input_slider("speed", "Velocidad", min=0, max=2, value=0, step=0.05),
                style="display:none;",
            ),
            class_="card purple col-center",
        ),
        # ---------------- centro: loss ----------------
        ui.div(
            ui.div("Loss & LR status", class_="card-title"),
            ui.div("Loss", class_="card-subtitle"),
            ui.div(ui.output_text("loss_val"), class_="valbox"),
            ui.div(ui.output_text("loss_tag"), class_="tag"),
            output_widget("loss_plot", width="100%", height=f"{PLOT_H_GREEN}px"),
            ui.div("Learning rate", class_="card-subtitle"),
            output_widget("lr_plot", width="100%", height=f"{PLOT_H_GREEN}px"),
            class_="card green col-loss",
        ),
        # ---------------- derecha: neuronas muertas (arriba) y gradiente (abajo) ----------------
        ui.div(
            ui.div(
                ui.div(
                    ui.div("Death neuron status", class_="card-title"),
                    ui.div(ui.output_text("dead_val"), class_="valbox"),
                    ui.div(ui.output_text("dead_tag"), class_="tag"),
                    class_="card-left",
                ),
                ui.div(output_widget("dead_plot", width="100%", height="380px"), class_="card-plot"),
                class_="card blue",
            ),
            ui.div(
                ui.div(
                    ui.div("Grad status", class_="card-title"),
                    ui.div(
                        ui.div(ui.output_text("grad_man"), class_="valbox small"),
                        ui.span("×10"),
                        ui.div(ui.output_text("grad_exp"), class_="valbox small"),
                        class_="sci-row",
                    ),
                    ui.div(ui.output_text("grad_tag"), class_="tag"),
                    class_="card-left",
                ),
                ui.div(output_widget("grad_plot", width="100%", height="320px"), class_="card-plot"),
                class_="card orange",
            ),
            class_="col-stack col-plots",
        ),
        class_="main-row",
    ),
)

