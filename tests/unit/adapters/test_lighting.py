import sys
from copy import deepcopy
from types import SimpleNamespace

import pytest
from chimerax.core.errors import UserError

from src.adapters import lighting


@pytest.fixture
def graphics(monkeypatch):
    class Shader:
        next_id = 0

        def __init__(self, capabilities, _max_shadows):
            self.capabilities = capabilities
            Shader.next_id += 1
            self.program_id = Shader.next_id

        def insert_define_macros(self, source, *_args):
            return source

    gl = SimpleNamespace(deleted=[])
    gl.glDeleteProgram = gl.deleted.append
    monkeypatch.setitem(sys.modules, "OpenGL", SimpleNamespace(GL=gl))
    host = SimpleNamespace(Shader=Shader, OpenGLError=RuntimeError, OpenGLVersionError=RuntimeError)
    monkeypatch.setitem(sys.modules, "chimerax.graphics.opengl", host)

    class Render:
        SHADER_LIGHTING = 1
        SHADER_LIGHTING_NORMALS = 2
        SHADER_MULTISHADOW = 4
        SHADER_VOLUME_RAYCASTING = 8
        SHADER_ALL_WHITE = 16
        SHADER_NO_PROJECTION_MATRIX = 32

        def __init__(self):
            self.opengl_context = SimpleNamespace(shader_programs={})
            self.multishadow = SimpleNamespace(max_multishadows=lambda: 0)

        def _opengl_shader(self, caps):
            cache = self.opengl_context.shader_programs
            if caps not in cache:
                cache[caps] = Shader(caps, 0)
            return cache[caps]

        def _use_shader(self, shader):
            self.opengl_context.current_shader_program = shader

        def _bind_lighting_parameter_buffer(self, _shader):
            pass

        def done_current(self):
            pass

    view = SimpleNamespace(render=Render(), _use_opengl=lambda: True)
    for group, fields in lighting._CEL.items():
        setattr(view, group, SimpleNamespace(**deepcopy(fields)))
    view.lighting.key_light_intensity = 0.90
    view.silhouette.enabled = False
    return SimpleNamespace(main_view=view), gl


def test_cel_lighting_switches_only_lit_draws_and_releases_programs(graphics):
    session, gl = graphics
    view = session.main_view
    r = view.render
    original = lighting._appearance(view)
    lighting.set_scene_lighting(session, "cel")
    assert lighting.current_scene_lighting(session) == "cel"
    assert lighting.scene_lighting_baseline(session) == original
    overlay = r._opengl_shader(0)
    shader = r._opengl_shader(3)
    assert r._opengl_shader(3) is shader
    assert type(shader) is not type(overlay)
    lighting.set_scene_lighting(session, "cel")
    assert r._opengl_shader(3) is shader
    lighting.set_scene_lighting(session, "default")
    assert lighting.current_scene_lighting(session) == "default"
    assert r._opengl_shader(0) is overlay
    assert r._opengl_shader(3) is not shader
    assert gl.deleted == [shader.program_id]
    assert lighting._appearance(view) == original


def test_cel_keeps_selection_masks_and_other_native_passes_out_of_its_cache(graphics):
    session, gl = graphics
    render = session.main_view.render
    normals = render.SHADER_LIGHTING_NORMALS
    lit = render.SHADER_LIGHTING | normals
    passes = (normals, normals | render.SHADER_ALL_WHITE, render.SHADER_LIGHTING,
              lit | render.SHADER_VOLUME_RAYCASTING, lit | render.SHADER_NO_PROJECTION_MATRIX)
    lighting.set_scene_lighting(session, "cel")
    cel_surface = render._opengl_shader(lit)
    for flags in passes:
        program = render._opengl_shader(flags)
        assert program is render.opengl_context.shader_programs[flags]
        assert render._opengl_shader(lit) is cel_surface
    assert session.main_view._molcompose_cel.programs == [cel_surface]
    lighting.set_scene_lighting(session, "default")
    assert gl.deleted == [cel_surface.program_id]


def test_preset_and_session_restore_keep_the_right_default(graphics):
    session, _ = graphics
    view = session.main_view
    lighting.set_scene_lighting(session, "cel")
    with lighting.preset_lighting(session):
        with lighting.preset_lighting(session):
            assert lighting.current_scene_lighting(session) == "default"
            view.material.specular_reflectivity = 0.71
    saved = lighting.scene_lighting_baseline(session)
    assert saved["material"]["specular_reflectivity"] == 0.71
    with pytest.raises(ValueError, match="failed"):
        with lighting.preset_lighting(session):
            view.material.specular_reflectivity = 0.02
            raise ValueError("preset failed")
    assert lighting.scene_lighting_baseline(session) == saved
    lighting.set_scene_lighting(session, "default")
    view.material.specular_reflectivity = 0.01
    lighting.set_scene_lighting(session, "cel", baseline=saved)
    lighting.set_scene_lighting(session, "default")
    assert view.material.specular_reflectivity == 0.71


def test_unavailable_context_leaves_scene_untouched(graphics):
    session, _ = graphics
    view = session.main_view
    before = lighting._appearance(view)

    def not_ready():
        raise RuntimeError("graphics window unavailable")

    view._use_opengl = not_ready
    with pytest.raises(UserError, match="graphics context"):
        lighting.set_scene_lighting(session, "cel")
    assert lighting.current_scene_lighting(session) == "default"
    assert lighting._appearance(view) == before


def test_shader_modifies_only_fragment_light_and_rejects_an_unknown_template(graphics):
    shader = lighting._program_type()(3, 0)
    vertex = "void main(){ gl_Position = vec4(0); }"
    assert shader.insert_define_macros(vertex, 3, 0) == vertex
    fragment = f"void main(){{ {lighting._LIGHT_NORMAL} }}"
    result = shader.insert_define_macros(fragment, 3, 0)
    assert "ceil(4.0 * key_factor)" in result
    assert "ceil(4.0 * fill_factor)" in result
    with pytest.raises(UserError, match="shader"):
        shader.insert_define_macros("void main(){ unfamiliar_lighting(); }", 3, 0)
