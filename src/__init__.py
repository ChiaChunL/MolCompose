from chimerax.core.toolshed import BundleAPI

__version__ = "0.1.4"


class _MolComposeBundleAPI(BundleAPI):
    api_version = 1

    @staticmethod
    def initialize(session, bundle_info):
        from .core.blocks import is_block_name

        if getattr(session, "_molcompose_selector_cleanup", None) is not None:
            return

        def selector_removed(_trigger, name):
            # Closing a model deregisters its frozen selectors. ChimeraX 1.12
            # also stores them in Basic Actions for .cxs files. Remove that copy
            # so closing, saving and reopening cannot resurrect empty blocks.
            if is_block_name(name):
                session.basic_actions.remove(name)

        session._molcompose_selector_cleanup = session.toolshed.triggers.add_handler(
            "selector deregistered", selector_removed,
        )

    @staticmethod
    def finish(session, bundle_info):
        handler = getattr(session, "_molcompose_selector_cleanup", None)
        if handler is not None:
            handler.remove()
            del session._molcompose_selector_cleanup

    @staticmethod
    def get_class(class_name):
        if class_name == "CelLightingState":
            from .lighting_state import CelLightingState

            return CelLightingState
        return None

    @staticmethod
    def register_command(bundle_info, command_info, logger):
        from .commands import register_command

        register_command(command_info.name, logger)

    @staticmethod
    def start_tool(session, bundle_info, tool_info):
        if tool_info.name != "MolCompose":
            raise ValueError(f"Unknown MolCompose tool: {tool_info.name}")
        from .ui.tool import MolComposeTool

        return MolComposeTool(session, tool_info.name)


bundle_api = _MolComposeBundleAPI()
