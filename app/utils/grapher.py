import numpy as np
import plotly.graph_objects as go
from styles.css import COLOR_CURRENT, COLOR_DEAD, COLOR_GRAD, COLOR_LOSS, COLOR_LR
# --------------------------------------------------------------------------
# Graficas
# --------------------------------------------------------------------------
def layer_ticks(n_layers: int) -> list:
    """Capas con etiqueta en el eje X (n, ..., 1), para que no se amontonen."""
    step = 5 if n_layers <= 30 else 10
    return sorted({n_layers, 1, *range(step, n_layers, step)}, reverse=True)


def y_range_for(flat, log_y: bool, fixed_range=None):
    """
    Devuelve (rango del eje Y, valor base para ceros en escala log).
    El rango se calcula con toda la serie para que no se reescale al avanzar.
    En escala log los ceros no se pueden dibujar: se ponen en una base una decada
    por debajo del minimo positivo.
    """
    if fixed_range is not None:
        return list(fixed_range), None
    if flat is None:
        return ([-6, 0], 1e-6) if log_y else ([0, 1], None)
    v = flat[np.isfinite(flat)]
    if log_y:
        pos = v[v > 0]
        if pos.size == 0:
            return [-6, 0], 1e-6
        lo, hi = np.log10(pos.min()), np.log10(pos.max())
        pad = max((hi - lo) * 0.06, 0.1)
        return [lo - 1.4, hi + pad], 10 ** (lo - 1)
    hi = float(v.max()) if v.size else 1.0
    return [0, hi + max(hi * 0.08, 1.0)], None


def build_steps_fig(E, L, flat, step, color, ytitle, log_y=False, names=None,
                    fixed_range=None, fmt="{:.3g}", forward=False):
    """
    Serie continua: un punto por paso (época, capa). El eje completo se ve desde el inicio.
      forward=False: capas n -> 1 dentro de cada época (orden del backprop).
      forward=True : capas 1 -> n.
    """
    total = E * L
    idx = np.arange(total)
    epochs = idx // L + 1
    layers = (idx % L + 1) if forward else (L - idx % L)

    k = 0 if flat is None else int(min(step, total))
    yr, floor = y_range_for(flat, log_y, fixed_range)
    if flat is None:
        ys = [None] * total
        rawtxt = [""] * total
        mcolors = [color] * total
    else:
        plot_vals = [(floor if (log_y and v <= 0) else float(v)) for v in flat]
        ys = plot_vals[:k] + [None] * (total - k)
        rawtxt = [fmt.format(float(v)) for v in flat]
        mcolors = ["#aaaaaa" if (log_y and v <= 0) else color for v in flat]
    lnames = [names[int(l) - 1] if names else "" for l in layers]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=idx.tolist(),
            y=ys,
            mode="lines+markers",
            line=dict(color=color, width=1.5),
            marker=dict(size=4, color=mcolors),
            customdata=np.column_stack([epochs, layers, lnames, rawtxt]),
            hovertemplate="Época %{customdata[0]} · Capa %{customdata[1]}<br>%{customdata[2]}<br>"
            + ytitle
            + ": %{customdata[3]}<extra></extra>",
            connectgaps=False,
            showlegend=False,
        )
    )
    if k > 0:  # punto actual resaltado
        fig.add_trace(
            go.Scatter(
                x=[k - 1],
                y=[ys[k - 1]],
                mode="markers",
                marker=dict(size=12, color=COLOR_CURRENT, line=dict(width=2, color="white")),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # etiquetas del eje X: posición de cada capa dentro de su época, según el orden
    ticks = layer_ticks(L)
    pos_in_epoch = (lambda l: l - 1) if forward else (lambda l: L - l)
    tickvals = [e * L + pos_in_epoch(l) for e in range(E) for l in ticks]
    ticktext = [str(l) for _ in range(E) for l in ticks]

    # separadores y etiquetas de época
    shapes = [
        dict(type="line", xref="x", yref="paper", x0=e * L - 0.5, x1=e * L - 0.5, y0=0, y1=1,
             line=dict(color="#888", width=1, dash="dot"))
        for e in range(1, E)
    ]
    annotations = [
        dict(x=e * L + (L - 1) / 2, y=1.0, xref="x", yref="paper", yanchor="bottom",
             text=f"<b>época {e + 1}</b>", showarrow=False, font=dict(size=11))
        for e in range(E)
    ]
    if flat is None:
        annotations.append(
            dict(x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
                 text="Presiona ▶▶ Play para cargar la corrida", font=dict(size=14, color="#999"))
        )
    if flat is not None and log_y and any(v <= 0 for v in flat[:k]):
        annotations.append(
            dict(x=1, y=0, xref="paper", yref="paper", xanchor="right", yanchor="bottom",
                 text="puntos grises: valor 0 (dibujados en la base)", showarrow=False,
                 font=dict(size=10, color="#888"))
        )

    fig.update_layout(
        template="plotly_white",
        height=320,
        margin=dict(l=60, r=20, t=40, b=50),
        shapes=shapes,
        annotations=annotations,
    )
    fig.update_xaxes(
        range=[-0.5, total - 0.5],
        tickmode="array",
        tickvals=tickvals,
        ticktext=ticktext,
        tickfont=dict(size=9),
        showgrid=False,
        title="capas (1 → n) dentro de cada época" if forward else "capas (n → 1) dentro de cada época",
    )
    fig.update_yaxes(
        title=ytitle,
        type="log" if log_y else "linear",
        range=yr,
    )
    return fig


def build_loss_fig(E, loss, done, acc=None):
    k = 0 if loss is None else int(min(done, E))
    xs = list(range(1, k + 1))
    ys = [] if loss is None else [float(v) for v in loss[:k]]

    if loss is not None and len(loss):
        lo, hi = float(np.min(loss)), float(np.max(loss))
        pad = max((hi - lo) * 0.1, 0.05)
        yrange = [lo - pad, hi + pad]
    else:
        yrange = [0, 1]

    fig = go.Figure(
        go.Scatter(
            x=xs, y=ys, mode="lines+markers",
            line=dict(color=COLOR_LOSS, width=2), marker=dict(size=7, color=COLOR_LOSS),
            customdata=[[float(a)] for a in acc[:k]] if acc is not None else None,
            hovertemplate="Época %{x}<br>loss: %{y:.4f}"
            + ("<br>accuracy: %{customdata[0]:.4f}" if acc is not None else "")
            + "<extra></extra>",
            showlegend=False,
        )
    )
    fig.update_layout(template="plotly_white", height=300, margin=dict(l=55, r=15, t=10, b=45))
    fig.update_xaxes(range=[0.5, E + 0.5], dtick=1, title="época")
    fig.update_yaxes(range=yrange, title="loss")
    return fig


def build_lr_fig(E, lr, done, names=None):
    """Learning rate por época: una línea por columna del CSV (capa o grupo), eje Y logarítmico."""
    fig = go.Figure()
    k = 0 if lr is None else int(min(done, E))
    xs = list(range(1, k + 1))

    yrange = [-4, 0]   # sin datos: 1e-4 .. 1
    note = None
    if lr is not None and lr.size:
        pos = lr[np.isfinite(lr) & (lr > 0)]
        if pos.size:
            lo, hi = np.log10(pos.min()), np.log10(pos.max())
            pad = max((hi - lo) * 0.1, 0.3)    # si todo vale lo mismo, deja ±0.3 décadas
            yrange = [lo - pad, hi + pad]
        # if lr.shape[1] > 1:
        #     note = "igual en todas las capas" if np.allclose(lr, lr[:, :1]) else "varía entre capas"
        for j in range(lr.shape[1]):
            y = [float(v) if np.isfinite(v) and v > 0 else None for v in lr[:k, j]]
            name = names[j] if names else f"col {j + 1}"
            fig.add_trace(go.Scatter(
                x=xs, y=y, mode="lines+markers", opacity=0.55, name=name,
                line=dict(color=COLOR_LR, width=1.5), marker=dict(size=5, color=COLOR_LR),
                hovertemplate="Época %{x}<br>lr: %{y:.3e}<extra>" + name + "</extra>",
                showlegend=False,
            ))
        if note:
            fig.add_annotation(x=0.99, y=0.97, xref="paper", yref="paper", xanchor="right",
                               yanchor="top", showarrow=False, text=note,
                               font=dict(size=10, color="#888"))
    else:
        fig.add_annotation(x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
                           text="sin historial de learning rate", font=dict(size=14, color="#999"))

    fig.update_layout(template="plotly_white", margin=dict(l=55, r=15, t=10, b=45), hovermode="closest")
    fig.update_xaxes(range=[0.5, E + 0.5], dtick=1, title="época")
    fig.update_yaxes(type="log", range=yrange, title="learning rate")
    return fig

