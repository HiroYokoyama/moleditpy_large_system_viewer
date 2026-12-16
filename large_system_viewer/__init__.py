"""Large System Viewer: fast display of proteins, MD boxes and trajectories in MoleditPy.

Opens PDB, GRO, XYZ and SDF files of any size, draws them with VTK's impostor molecule
mapper and protein ribbons, and plays multi-frame files.  See DESIGN.md in the
repository for the design.
"""

import logging

logger = logging.getLogger(__name__)

PLUGIN_NAME = "Large System Viewer"
PLUGIN_VERSION = "1.1.0"
PLUGIN_AUTHOR = "HiroYokoyama"
PLUGIN_DESCRIPTION = (
    "Fast display of large systems: proteins (ribbons), solvated MD boxes and "
    "multi-frame PDB/GRO/XYZ/SDF trajectories with playback, periodic boxes and a "
    "Large System (Fast) 3D style. Other plugins can add trajectory readers and "
    "follow the open files through the moleditpy_trajectory API. "
    "Co-authored with 13ray0914."
)
PLUGIN_CATEGORY = "Visualization"
PLUGIN_TAGS = ["Visualization", "File", "MD"]
PLUGIN_DEPENDENCIES = []
PLUGIN_OPTIONAL_DEPENDENCIES = []
PLUGIN_SUPPORTED_MOLEDITPY_VERSION = ">=5.0.0, <6.0.0"
PLUGIN_LICENSE = "LGPL-3.0-or-later"

EXTENSIONS = (".pdb", ".ent", ".gro", ".xyz", ".sdf")
OPENER_PRIORITY = 10

_controller = None
# The active controller is kept on the main window too: the host runs initialize() again
# when plugins are installed or reloaded, and the earlier controller must be shut down.
_ACTIVE_ATTR = "_large_system_viewer_controller"


def initialize(context):
    global _controller
    try:
        from . import host
        from .controller import STYLE_NAME, Controller
    except ImportError as exc:  # numpy / host modules missing
        logger.error("Large System Viewer is not available: %s", exc)
        return

    mw = context.get_main_window()
    controller = Controller(context)
    previous = getattr(mw, _ACTIVE_ATTR, None) if mw is not None else None
    if previous is not None:
        try:
            if getattr(previous, "session", None) is not None:
                controller.take_over_session(previous)
            previous.shutdown()
        except Exception:
            logger.exception(
                "Large System Viewer: shutting down the earlier load failed"
            )

    _controller = controller
    if mw is not None:
        setattr(mw, _ACTIVE_ATTR, controller)

    context.register_3d_style(STYLE_NAME, controller.draw)
    for ext in EXTENSIONS:
        context.register_file_opener(
            ext, controller.open_file, priority=OPENER_PRIORITY
        )
    context.register_drop_handler(controller.drop_file, priority=OPENER_PRIORITY)
    context.add_menu_action(
        "Settings/Large System Viewer Settings...",
        lambda *_args: controller.show_panel(),
        text="Large System Viewer Settings...",
    )
    for axis in ("x", "y", "z"):
        context.add_menu_action(
            f"View/Along Axis/From +{axis.upper()}",
            lambda *_args, axis=axis: controller.view_from_axis(axis),
        )
    context.add_menu_action(
        "View/Toggle Orthographic Projection", controller.toggle_orthographic
    )
    context.register_save_handler(controller.state)
    context.register_load_handler(controller.restore)
    context.register_document_reset_handler(controller.document_reset)

    if mw is not None:
        from . import api

        controller.hub = api.install(mw, controller)
    host.install_molecule_hook(mw, controller.on_new_molecule)
    host.install_export_guard(mw, controller.export_blocked)
    if controller.session is not None:

        def refresh_after_reload():
            if getattr(mw, _ACTIVE_ATTR, None) is controller:
                controller.refresh()
                controller._sync_panel()

        controller._later(refresh_after_reload)
