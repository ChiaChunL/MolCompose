"""View-scoped cel lighting for ChimeraX molecular drawings."""

from contextlib import contextmanager
from copy import deepcopy

from chimerax.core.errors import UserError

# These are the only scene properties touched by the lighting selector.
_CEL = {
    "lighting": {
        "key_light_direction": (0.42, -0.48, -0.77),
        "key_light_color": (1.0, 0.98, 0.95),
        "key_light_intensity": 0.62,
        "fill_light_direction": (-0.82, 0.30, -0.49),
        "fill_light_color": (0.67, 0.90, 0.95),
        "fill_light_intensity": 0.30,
        "ambient_light_color": (1.0, 1.0, 1.0),
        "ambient_light_intensity": 0.56,
        "move_lights_with_camera": True,
        "depth_cue": False,
        "shadows": False,
        "multishadow": 0,
    },
    "material": {
        "ambient_reflectivity": 1.0,
        "diffuse_reflectivity": 0.84,
        "specular_reflectivity": 0.0,
    },
    "silhouette": {
        "enabled": True,
        "color": (26 / 255, 43 / 255, 49 / 255, 1.0),
        "thickness": 2.0,
        "depth_jump": 0.025,
    },
}


def _appearance(view):
    result = {}
    for group, fields in _CEL.items():
        obj = getattr(view, group)
        values = {}
        for name in fields:
            value = getattr(obj, name)
            values[name] = value.tolist() if hasattr(value, "tolist") else value
        result[group] = values
    return result


def _apply(view, appearance):
    for group, fields in _CEL.items():
        obj = getattr(view, group)
        for name in fields:
            value = appearance[group][name]
            previous = getattr(obj, name)
            if hasattr(previous, "dtype"):
                import numpy

                value = numpy.asarray(value, dtype=previous.dtype)
            setattr(obj, name, value)
    view.update_lighting = True
    view.redraw_needed = True


# Only the fragment shader contains this statement. Its two light factors are
# evaluated per pixel after transforming the surface normal into camera space.
_LIGHT_NORMAL = "vec3 R = normalize(reflect(key_light_direction,N1));"
_CEL_FACTORS = """
    key_factor = ceil(4.0 * key_factor) * 0.25;
    fill_factor = ceil(4.0 * fill_factor) * 0.25;
    """


def _program_type():
    from chimerax.graphics.opengl import Shader

    class CelShader(Shader):
        def insert_define_macros(self, source, capabilities, max_shadows):
            # Use the running host's shader templates, including its instancing,
            # clipping and transparency passes. Vertex and overlay code is intact.
            if "gl_Position" not in source:
                if source.count(_LIGHT_NORMAL) != 1:
                    raise UserError("This ChimeraX lighting shader does not support Cel lighting")
                source = source.replace(_LIGHT_NORMAL, _CEL_FACTORS + _LIGHT_NORMAL)
            return super().insert_define_macros(source, capabilities, max_shadows)

    return CelShader


class _CelLighting:
    """Select cel programs only in the main view's renderer and GL context."""

    def __init__(self, view, baseline):
        self.baseline = baseline
        self.render = render = view.render
        self.native_shader = render._opengl_shader
        self.original_override = vars(render).get("_opengl_shader")
        self.program_type = _program_type()
        self.programs = []
        # Preflight the host shader and driver before changing scene state.
        self.program(render.SHADER_LIGHTING | render.SHADER_LIGHTING_NORMALS)

    def program(self, capabilities):
        render = self.render
        cache = render.opengl_context.shader_programs
        key = (self, capabilities)
        if key not in cache:
            from OpenGL import GL

            shader = self.program_type(capabilities, render.multishadow.max_multishadows())
            try:
                render._bind_lighting_parameter_buffer(shader)
                if capabilities & render.SHADER_MULTISHADOW:
                    GL.glUseProgram(shader.program_id)
                    render.multishadow._set_multishadow_shader_constants(shader)
                    render.opengl_context.current_shader_program = None
            except Exception:
                GL.glDeleteProgram(shader.program_id)
                raise
            self.programs.append(shader)
            cache[key] = shader
        return cache[key]

    def shader(self, capabilities):
        r = self.render
        # Highlight masks keep geometry normals but turn lighting off. Their
        # shader has no lighting_block. Depth and screen-space passes are native too.
        surface_lighting = r.SHADER_LIGHTING | r.SHADER_LIGHTING_NORMALS
        native_passes = (r.SHADER_ALL_WHITE | getattr(r, "SHADER_NO_PROJECTION_MATRIX", 0)
                         | getattr(r, "SHADER_VOLUME_RAYCASTING", 0))
        if capabilities & surface_lighting != surface_lighting or capabilities & native_passes:
            return self.native_shader(capabilities)
        # The native program resolves per-drawing overrides such as NO_CLIP_PLANES.
        # Ask the host once for new permutations, then reuse its normalised flags.
        native = r.opengl_context.shader_programs.get(capabilities)
        if native is None:
            native = self.native_shader(capabilities)
        program = self.program(native.capabilities)
        r._use_shader(program)
        return program

    def remove(self):
        from OpenGL import GL

        r = self.render
        if self.original_override is None:
            del r._opengl_shader
        else:
            r._opengl_shader = self.original_override
        cache = r.opengl_context.shader_programs
        for key in list(cache):
            if isinstance(key, tuple) and key[0] is self:
                del cache[key]
        for shader in self.programs:
            GL.glDeleteProgram(shader.program_id)
        self.programs.clear()
        r.opengl_context.current_shader_program = None


def current_scene_lighting(session):
    view = getattr(session, "main_view", None)
    return "cel" if getattr(view, "_molcompose_cel", None) is not None else "default"


def scene_lighting_baseline(session):
    view = getattr(session, "main_view", None)
    active = getattr(view, "_molcompose_cel", None)
    return deepcopy(active.baseline) if active is not None else None


def set_scene_lighting(session, mode, *, baseline=None):
    """Switch lighting while preserving the model, its colours and the camera."""
    if mode not in ("default", "cel"):
        raise UserError("Lighting must be default or cel")
    view = getattr(session, "main_view", None)
    active = getattr(view, "_molcompose_cel", None)
    if mode == current_scene_lighting(session):
        if active is not None and baseline is not None:
            active.baseline = deepcopy(baseline)
        return
    if view is None or view.render is None:
        raise UserError("Cel lighting requires a ChimeraX graphics window or offscreen renderer")
    from chimerax.graphics.opengl import OpenGLError, OpenGLVersionError

    try:
        if not view._use_opengl():
            raise UserError("The ChimeraX graphics window is not ready for Cel lighting")
    except (OpenGLError, OpenGLVersionError) as error:
        raise UserError(f"Could not activate the Cel lighting graphics context: {error}") from error
    try:
        if mode == "default":
            active.remove()
            del view._molcompose_cel
            _apply(view, active.baseline)
            return
        before = _appearance(view)
        active = _CelLighting(view, deepcopy(baseline) if baseline is not None else before)
        view.render._opengl_shader = active.shader
        try:
            _apply(view, _CEL)
        except Exception:
            active.remove()
            _apply(view, before)
            raise
        view._molcompose_cel = active
    except (OpenGLError, OpenGLVersionError) as error:
        raise UserError(f"ChimeraX could not configure Cel lighting: {error}") from error
    finally:
        view.render.done_current()


@contextmanager
def preset_lighting(session):
    """Keep the lighting override while a preset establishes its own defaults."""
    previous = scene_lighting_baseline(session)
    if previous is None:
        yield
        return
    set_scene_lighting(session, "default")
    try:
        yield
        previous = None  # Accept the completed preset's new baseline.
    finally:
        set_scene_lighting(session, "cel", baseline=previous)
