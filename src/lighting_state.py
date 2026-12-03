"""Restore the Cel renderer and its previous lighting from a ChimeraX session."""

from chimerax.core.errors import UserError
from chimerax.core.state import StateManager

from .adapters.lighting import current_scene_lighting, scene_lighting_baseline, set_scene_lighting


class CelLightingState(StateManager):
    def __init__(self, session):
        self.session = session

    @classmethod
    def register(cls, session):
        manager = getattr(session, "molcompose_lighting", None)
        if manager is None:
            session.molcompose_lighting = manager = cls(session)
        return manager

    def include_state(self):
        return current_scene_lighting(self.session) == "cel"

    def take_snapshot(self, session, flags):
        return {"baseline": scene_lighting_baseline(session)}

    @classmethod
    def restore_snapshot(cls, session, data):
        from chimerax.core.triggerset import DEREGISTER

        def restore_lighting(_trigger, _session):
            # The host restores its native lighting and material first.
            if not session.restore_options.get("error encountered"):
                try:
                    set_scene_lighting(session, "cel", baseline=data["baseline"])
                except UserError as error:
                    session.logger.warning(f"Could not restore MolCompose Cel lighting: {error}")
                from .commands import notify_state_changed

                notify_state_changed(session)
            return DEREGISTER

        session.triggers.add_handler("end restore session", restore_lighting)
        return cls.register(session)

    def reset_state(self, session):
        if self.include_state():
            set_scene_lighting(session, "default")
