
from controllers.dashboard import dashboard_server
from controllers.compare import compare_server


def server(input, output, session):
    dashboard_server(input, output, session)
    compare_server(input, output, session)