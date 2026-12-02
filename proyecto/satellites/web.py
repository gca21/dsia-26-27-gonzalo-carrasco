"""Compatibility entry point for the Orbit Watch HTTP API."""

from satellites.presentation.api_server import (
    DashboardRequestHandler,
    DashboardServer,
    main,
    parse_args,
)

__all__ = ["DashboardRequestHandler", "DashboardServer", "main", "parse_args"]


if __name__ == "__main__":
    import logging

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    main()
