from shiny import App, ui

from styles.css import CSS
from styles.compare import CMP_SAVE_JS, CMP_CSS
from views.dashboard import dashboard_ui
from views.compare import compare_ui
from server import server

app_ui = ui.page_navbar(
    ui.nav_spacer(),
    ui.nav_panel("Dashboard", dashboard_ui),
    ui.nav_panel("Compare", compare_ui()),
    title="Banco de pruebas CNN",
    id="view",
    header=ui.tags.style(CSS + CMP_CSS),
    fillable=False,
)

app = App(app_ui, server)