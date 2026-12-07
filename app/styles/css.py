from my_conf import PLOT_H_GREEN
# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------

COLOR_LOSS = "#1b9e8e"
COLOR_DEAD = "#1A8ADAED"
COLOR_GRAD = "#f28c00"
COLOR_CURRENT = "#e63946"
COLOR_LR = "#9b59b6"
BEST_BADGE_COLOR = "#f5c518"

VALUE_BOX_COLOR = "#918484"

CSS = """
body { background:#fafafa; }
.app-title { margin:8px 0 12px; }
.navbar-brand { font-size:1.75rem; font-weight:500; }

/* ---------- layout: [arch + config] [loss + métricas] [neuronas muertas / gradiente] ---------- */
.main-row { display:flex; gap:1rem; align-items:stretch; width:100%;
            height:calc(100vh - 100px); }   /* alto fijo: ninguna columna puede estirar la fila */
.main-row > * { min-width:0; min-height:0; }
.col-center { flex:3;   display:flex; flex-direction:column; gap:10px; overflow-y:auto; }
.col-loss   { flex:2.6; overflow-y:hidden; }
.col-plots  { flex:6; }
.col-stack  { display:flex; flex-direction:column; gap:1rem; }
.col-plots > .card { flex:1 1 0; min-height:0; overflow:hidden; }
.col-center .form-group { margin-bottom:0; }
.col-center .btn { width:100%; }

/* ---------- tarjetas ---------- */
.card   { border:3px solid; border-radius:16px; padding:12px 14px; background:#fff; }
.purple { border-color:#7b2cbf; }
.green  { border-color:#1b9e8e; display:flex; flex-direction:column; gap:6px; }
.blue   { border-color:""" + COLOR_DEAD + """; display:flex; gap:14px; }
.orange { border-color:#f28c00; display:flex; gap:14px; }
.card-left { width:124px; flex-shrink:0; display:flex; flex-direction:column; gap:8px; }
.card-plot { flex:1; min-width:0; align-self:center; }
.card.blue, .card.orange { flex-direction:row; align-items:stretch; }

/* ---------- textos y cajas de valor ---------- */
.card-title { font-weight:700; letter-spacing:.04em; text-transform:uppercase; }
.card-subtitle { font-size:.85rem; font-weight:400; letter-spacing:.02em;
                 opacity:.65; margin-top:-4px; margin-bottom:4px; }
.valbox { border:2px solid """ + VALUE_BOX_COLOR + """; border-radius:6px; padding:6px 10px;
          font-family:monospace; font-size:1.4rem; min-width:80px; text-align:center; }
.valbox.small { font-size:1.1rem; min-width:64px; }
.tag { font-size:.8rem; color:#666; min-height:1.1em; }
.sci-row { display:flex; align-items:center; gap:6px; }
/* cajas de valor más angostas: el alto y el tamaño de letra no cambian */
.blue .card-left .valbox { width:100%; }   /* ancho fijo en px (antes 67% de la columna) */.valbox.small { min-width:44px; padding-left:4px; padding-right:4px; }   /* gradiente: antes 64px */
.sci-row { gap:4px; }
.sci-row > span { font-size:.8rem; }                           /* el ×10 más pequeño */

/* ---------- imagen de arquitectura (el recuadro conserva su tamaño al cambiar la imagen) ---------- */
.img-box { flex:none; aspect-ratio:1.1 / 1;   /* ancho / alto: ajústalo a la proporción de tus SVG */
           border-radius:12px; overflow:hidden; }
.img-box .shiny-image-output { width:100% !important; height:100% !important; }
.img-box img { display:block; width:100% !important; height:100% !important; object-fit:contain; }

/* ---------- config: etiquetas | valores | imagen ---------- */
.cfg-col { flex:none; display:flex; flex-direction:row; align-items:center; gap:14px; }
.cfg-rows { display:grid; grid-template-columns:max-content 1fr; column-gap:14px; row-gap:6px;
            align-items:center; min-width:0; }
.cfg-col .cfg-rows { flex:1; }
.cfg-rows .cfg-row { display:contents; }   /* etiqueta y valor pasan a ser celdas del grid compartido */
.cfg-label { white-space:nowrap; font-family:monospace; font-weight:600; }
.fixed-val { font-family:monospace; }
.ds-side { flex:none; display:flex; flex-direction:column; align-items:center; gap:6px; }
.ds-img { width:90px; height:90px; border:2px solid #4a90d9; display:flex;
          justify-content:center; align-items:center; overflow:hidden; }
.ds-img img { max-width:100%; max-height:100%; image-rendering:pixelated; }

/* métricas: una columna, con scroll, ocupa el resto de la tarjeta verde */
.metrics-scroll { flex:1 1 0; min-height:0; overflow-y:auto; }
.cfg-rows.metrics-grid { grid-template-columns:max-content 1fr; font-size:.8rem; column-gap:12px; row-gap:4px; }
.metrics-grid .cfg-label { white-space:normal; overflow-wrap:anywhere; }
.metrics-box { flex:1 1 0; min-height:0; display:flex; flex-direction:column; }

/* ---------- gráficas plotly: ancho completo y alto fijo (no cambian al redibujarse) ---------- */
.card-plot .shiny-ipywidget-output, .green .shiny-ipywidget-output,
.card-plot .jupyter-widgets,        .green .jupyter-widgets,
.card-plot .plotly-graph-div,       .green .plotly-graph-div { width:100% !important; }
.blue .card-plot, .orange .card-plot { height:320px; overflow:hidden; }
.blue .card-plot .shiny-ipywidget-output, .orange .card-plot .shiny-ipywidget-output,
.blue .card-plot .jupyter-widgets,        .orange .card-plot .jupyter-widgets,
.blue .card-plot .plotly-graph-div,       .orange .card-plot .plotly-graph-div { height:320px !important; }
.green .shiny-ipywidget-output, .green .jupyter-widgets, .green .plotly-graph-div { height:""" + str(PLOT_H_GREEN) + """px !important; }
.side-slot { height:240px; }   /* ajusta al alto que tenga tu bloque de hiperparámetros */
.side-slot .shiny-html-output { height:100%; display:flex; flex-direction:column; gap:6px; }
.side-slot .metrics-card { flex:1 1 0; min-height:0; overflow-y:auto; }

/* ---------- run config ---------- */
.side-head { display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:4px; }
.side-head .form-group { margin:0; }
.side-head select { height:28px; padding:2px 24px 2px 8px; font-size:12px; }
"""


# plotly solo recalcula su ancho con el evento 'resize' de la ventana: lo disparamos
# cada vez que cambia el tamano de una tarjeta con grafica.
RESIZE_JS = """
(function () {
  var pending = null;
  function kick() {
    clearTimeout(pending);
    pending = setTimeout(function () { window.dispatchEvent(new Event('resize')); }, 100);
  }
  function watch() {
    document.querySelectorAll('.card-plot, .card.green').forEach(function (el) {
      if (!el._ro) { el._ro = new ResizeObserver(kick); el._ro.observe(el); }
    });
  }
  document.addEventListener('DOMContentLoaded', watch);
  $(document).on('shiny:connected shiny:idle', watch);
  setTimeout(kick, 1500);
})();
.best-badge { margin-left:8px; padding:1px 8px; border-radius:10px; background:red; color:#222;
              .best-badge { margin-left:8px; padding:1px 8px; border-radius:10px; background:red;
              color:""" + BEST_BADGE_COLOR + """;
              font-size:.7rem; letter-spacing:.02em; text-transform:none; vertical-align:middle; }
.cmp-best .cmp-img { border-color:red; box-shadow:0 0 0 2px; }
"""

