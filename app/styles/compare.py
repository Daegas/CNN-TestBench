from styles.css import COLOR_DEAD, COLOR_LR

CMP_CSS = """
.cmp-form { display:flex; flex-wrap:wrap; align-items:flex-end; gap:12px 18px; margin-bottom:1rem; }
.cmp-form .form-group { margin-bottom:0; }
.cmp-form .card-title { width:100%; }

/* cada fila: mismo alto y mismos anchos que las columnas de la vista principal (3 / 6 / 2.6) */
.cmp-row { display:flex; gap:1rem; height:360px; margin-bottom:1rem; }
.cmp-row > .card { min-width:0; min-height:0; overflow:hidden; }
.cmp-img { flex:3; display:flex; flex-direction:column; gap:6px; }
.cmp-img img { flex:1 1 0; min-height:0; width:100%; object-fit:contain; }
.cmp-plot { flex:6; display:flex; flex-direction:row; align-items:stretch; gap:14px; }
.cmp-log  { flex:2.6; }
.cmp-plot.c-loss    { border-color:#1b9e8e; }
.cmp-plot.c-grad    { border-color:#f28c00; }
.cmp-plot.c-neurons { border-color:""" + COLOR_DEAD + """; }
.cmp-plot .card-plot { align-self:center; height:320px; overflow:hidden; }
.cmp-plot .shiny-ipywidget-output, .cmp-plot .jupyter-widgets, .cmp-plot .plotly-graph-div
    { width:100% !important; height:320px !important; }
.cmp-plot .card-left .valbox { width:107px; }
/* 1. botones de guardar (sin esto salen pegados a la izquierda y no se acomodan) */
.cmp-save { display:flex; gap:6px; flex-wrap:wrap; margin-left:auto; align-self:center; }
.cmp-save .btn { white-space:nowrap; }

/* 2. borde del tipo "lr" (sin esto la tarjeta de learning rate queda sin color) */
.cmp-plot.c-lr { border-color:""" + COLOR_LR + """; }

/* 3. borde dorado del primer lugar (solo si quieres conservarlo) */
.cmp-best .cmp-img { border-color:#d4a017; box-shadow:0 0 0 2px #d4a01755; }

"""

CMP_SAVE_JS = """
const CMP_PARTS = {
  arch_plot: [[0,1]],
  plot:      [[1,1]],
  plot_log:  [[1,2]],
  all:       [[0,2]],
  arch:      [[0,0]],
  log:       [[2,2]],
};

async function cmpSave(mode){
  const host = document.getElementById('cmp_rows');
  const rows = host ? host.querySelectorAll('.cmp-row') : [];
  if(!rows.length){ alert('Primero da Compare.'); return; }

  let node = host;
  while(node && (node.offsetWidth === 0 || node.offsetHeight === 0)) node = node.parentElement;
  if(!node){ alert('No encontré contenedor para capturar.'); return; }

  const nr = node.getBoundingClientRect();
  const ranges = CMP_PARTS[mode];

  const boxes = ranges.map(([a, b]) => {
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    rows.forEach(r => {
      const ra = r.children[a].getBoundingClientRect();
      const rb = r.children[b].getBoundingClientRect();
      x0 = Math.min(x0, ra.left);  x1 = Math.max(x1, rb.right);
      y0 = Math.min(y0, ra.top, rb.top);  y1 = Math.max(y1, ra.bottom, rb.bottom);
    });
    return {x0, x1, y0, y1};
  });

  const bg = getComputedStyle(document.body).backgroundColor;
  const canvas = await htmlToImage.toCanvas(node, {
    pixelRatio: 2,
    backgroundColor: bg,
    skipFonts: true,
    filter: n => !(n.classList && n.classList.contains('modebar-container')),
  });

  const k = canvas.width / nr.width;
  const GAP = 12 * k;

  const pieces = boxes.map(bx => {
    const sx = Math.max(0, (bx.x0 - nr.left) * k);
    const sy = Math.max(0, (bx.y0 - nr.top)  * k);
    const sw = Math.min(canvas.width  - sx, (bx.x1 - bx.x0) * k);
    const sh = Math.min(canvas.height - sy, (bx.y1 - bx.y0) * k);
    return {sx, sy, sw, sh};
  });
  if(pieces.some(p => !(p.sw > 0 && p.sh > 0))){ alert('La captura salió vacía.'); return; }

  const W = pieces.reduce((s, p) => s + p.sw, 0) + GAP * (pieces.length - 1);
  const H = Math.max(...pieces.map(p => p.sh));
  const out = document.createElement('canvas');
  out.width = W; out.height = H;
  const ctx = out.getContext('2d');
  ctx.fillStyle = bg; ctx.fillRect(0, 0, W, H);
  let x = 0;
  pieces.forEach(p => {
    ctx.drawImage(canvas, p.sx, p.sy, p.sw, p.sh, x, 0, p.sw, p.sh);
    x += p.sw + GAP;
  });

  out.toBlob(blob => {
    const el = document.createElement('a');
    const kind = (document.querySelector('input[name=cmp_type]:checked') || {}).value || 'compare';
    el.href = URL.createObjectURL(blob);
    el.download = `compare_${kind}_${mode}_${Date.now()}.png`;
    el.click();
    URL.revokeObjectURL(el.href);
  }, 'image/png');
}
"""