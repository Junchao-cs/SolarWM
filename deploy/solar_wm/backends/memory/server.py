"""Use the shared web/control/media server with Memory capabilities.

The shared service supplies the player and static assets. Importing this
module does not import its model worker or its acceleration implementation.
Authentication and leases remain responsibilities of the shared gateway.
"""
from pathlib import Path
from deploy.solar_wm.web.server import serve as serve_web
from .preparation_progress import PreparationProgress

__all__ = ["serve"]


def serve(state, output, *, compiler_root=None):
    progress = (PreparationProgress(Path(compiler_root), state.row["deployment_id"])
                if compiler_root is not None else None)
    return serve_web(state, output, preparation_progress=progress)
