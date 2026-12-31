#!/usr/bin/env python3
"""GPU preview of a fly-through scene, drawn with OpenGL."""

from __future__ import annotations

import ctypes
import ctypes.util
import math
import sys

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QMatrix4x4, QSurfaceFormat, QVector3D
from PySide6.QtOpenGL import (QOpenGLBuffer, QOpenGLShader, QOpenGLShaderProgram,
                              QOpenGLTexture, QOpenGLVertexArrayObject)
from PySide6.QtOpenGLWidgets import QOpenGLWidget

GL_DEPTH_TEST = 0x0B71
GL_COLOR_BUFFER_BIT = 0x00004000
GL_DEPTH_BUFFER_BIT = 0x00000100
GL_TRIANGLES = 0x0004
GL_UNSIGNED_INT = 0x1405
GL_FLOAT = 0x1406
GL_FALSE = 0


def _draw_elements(count):
    """Draw the bound index buffer. Qt's wrapper cannot pass a zero offset."""
    if sys.platform == "darwin":
        lib = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/OpenGL.framework/OpenGL")
    elif sys.platform == "win32":
        lib = ctypes.WinDLL("opengl32")
    else:
        lib = ctypes.cdll.LoadLibrary(ctypes.util.find_library("GL") or "libGL.so.1")
    lib.glDrawElements.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.c_uint, ctypes.c_void_p]
    lib.glDrawElements.restype = None
    lib.glDrawElements(GL_TRIANGLES, int(count), GL_UNSIGNED_INT, None)

SKY_VERTEX = """
#version 330 core
out vec2 vUv;
void main() {
    vec2 pos = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    vUv = pos;
    gl_Position = vec4(pos * 2.0 - 1.0, 0.0, 1.0);
}
"""

SKY_FRAGMENT = """
#version 330 core
in vec2 vUv;
uniform vec3 skyTop;
uniform vec3 skyHorizon;
uniform vec3 rayForward;
uniform vec3 rayRight;
uniform vec3 rayUp;
uniform float useRay;
out vec4 frag;
void main() {
    float t = clamp(vUv.y, 0.0, 1.0);
    if (useRay > 0.5) {
        // Shade by height above the horizon, so the sky tilts with the camera.
        vec2 d = vUv * 2.0 - 1.0;
        vec3 ray = normalize(rayForward + d.x * rayRight + d.y * rayUp);
        t = sqrt(clamp(ray.z / 0.45, 0.0, 1.0));
    }
    frag = vec4(mix(skyHorizon, skyTop, t) / 255.0, 1.0);
}
"""

TERRAIN_VERTEX = """
#version 330 core
layout(location = 0) in vec3 pos;
layout(location = 1) in vec2 uv;
layout(location = 2) in vec2 gridUv;
uniform mat4 mvp;
out vec2 vUv;
out vec2 vGridUv;
out vec3 vWorld;
void main() {
    vUv = uv;
    vGridUv = gridUv;
    vWorld = pos;
    gl_Position = mvp * vec4(pos, 1.0);
}
"""

TERRAIN_FRAGMENT = """
#version 330 core
in vec2 vUv;
in vec2 vGridUv;
in vec3 vWorld;
uniform sampler2D tex;
uniform sampler2D vis;
uniform vec3 eye;
uniform vec3 skyHorizon;
uniform float fog;
out vec4 frag;
void main() {
    vec3 colour = texture(tex, vUv).rgb;
    float visibility = texture(vis, vGridUv).r;
    float depth = length(vWorld - eye);
    float far = max(depth - fog, 0.0) / max(fog, 1.0);
    float keep = visibility * exp(-far * far);
    colour = mix(skyHorizon / 255.0, colour, keep);
    frag = vec4(colour, 1.0);
}
"""


def surface_format():
    """OpenGL format used by the fly-through preview."""
    fmt = QSurfaceFormat()
    fmt.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
    if sys.platform == "darwin":
        fmt.setVersion(4, 1)
    else:
        fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24)
    return fmt


def prepare_app_format():
    """Set the process-wide OpenGL format before QApplication is created.

    On macOS this must happen first. Otherwise the preview can draw correctly
    offscreen and still show the window itself on screen.
    """
    QSurfaceFormat.setDefaultFormat(surface_format())


def mesh_from_terrain(terrain):
    """Build a triangle mesh from a fly-through height grid."""
    z = np.asarray(terrain.z, np.float32)
    rows, cols = z.shape
    cell = float(terrain.cell)
    texture = np.asarray(terrain.texture)
    if texture.dtype != np.uint8:
        texture = np.clip(texture, 0, 255).astype(np.uint8)
    if texture.ndim == 2:
        texture = np.repeat(texture[..., None], 3, axis=2)
    visibility = np.clip(np.asarray(terrain.visibility, np.float32), 0.0, 1.0)
    placement = np.asarray(terrain.placement, np.float64)

    rr, cc = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    x = (cc + 0.5) * cell
    y = (rows - rr - 0.5) * cell
    height = np.nan_to_num(z, nan=0.0)
    u = (cc + 0.5 - placement[0]) / max(placement[2], 1e-6)
    v = 1.0 - (rr + 0.5 - placement[1]) / max(placement[3], 1e-6)
    grid_u = (cc + 0.5) / cols
    grid_v = 1.0 - (rr + 0.5) / rows
    vertices = np.column_stack([
        x.ravel(), y.ravel(), height.ravel(),
        u.ravel(), v.ravel(), grid_u.ravel(), grid_v.ravel(),
    ]).astype(np.float32)

    index = np.arange(rows * cols, dtype=np.uint32).reshape(rows, cols)
    i00 = index[:-1, :-1].ravel()
    i10 = index[:-1, 1:].ravel()
    i01 = index[1:, :-1].ravel()
    i11 = index[1:, 1:].ravel()
    indices = np.column_stack([i00, i10, i11, i00, i11, i01]).ravel()
    return {
        "vertices": np.ascontiguousarray(vertices),
        "indices": np.ascontiguousarray(indices),
        "texture": np.ascontiguousarray(np.flipud(texture)),
        "visibility": np.ascontiguousarray(np.flipud(visibility)),
        "fog": float(terrain.span) * 1.8,
    }


class TerrainGLView(QOpenGLWidget):
    """Interactive OpenGL view of the survey terrain."""

    dragged = Signal(float, float)
    wheeled = Signal(float)
    pressed = Signal()
    released = Signal()
    mode_key = Signal(int)
    failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFormat(surface_format())
        self.setMinimumSize(640, 360)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(False)
        self._press = None
        self._mesh = None
        self._pending = None
        self._ready = False
        self._error = None
        self.eye = np.array([0.0, 0.0, 100.0])
        self.aim = np.array([0.0, 1.0, 0.0])
        self.fov = 58.0
        self.bank = 0.0

    def available(self):
        return self._error is None

    def set_scene(self, scene):
        key, _label, terrain = scene["preview_job"]
        self._pending = mesh_from_terrain(terrain)
        self.update()

    def set_camera(self, eye, aim, fov, bank=0.0):
        self.eye = np.asarray(eye, np.float64)
        self.aim = np.asarray(aim, np.float64)
        self.fov = float(fov)
        self.bank = float(bank)
        self.update()

    def show_frame(self, frame, smooth=True):
        """Keep the CPU preview API available if a caller still sends a frame."""
        return

    def initializeGL(self):
        try:
            self._gl = self.context().functions()
            self._gl.initializeOpenGLFunctions()
            self._sky = self._program(SKY_VERTEX, SKY_FRAGMENT)
            self._terrain = self._program(TERRAIN_VERTEX, TERRAIN_FRAGMENT)
            self._vao = QOpenGLVertexArrayObject(self)
            self._vao.create()
            self._vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            self._ibo = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
            self._vbo.create()
            self._ibo.create()
            self._sky_vao = QOpenGLVertexArrayObject(self)
            self._sky_vao.create()
            self._texture = None
            self._visibility = None
            self._index_count = 0
            self._gl.glEnable(GL_DEPTH_TEST)
            self.context().aboutToBeDestroyed.connect(self.cleanup_gl)
            self._ready = True
        except Exception as error:
            self._error = str(error) or type(error).__name__
            self.failed.emit(self._error)

    def _program(self, vertex, fragment):
        program = QOpenGLShaderProgram(self)
        if not program.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, vertex):
            raise RuntimeError(program.log() or "The preview vertex shader did not compile.")
        if not program.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, fragment):
            raise RuntimeError(program.log() or "The preview fragment shader did not compile.")
        if not program.link():
            raise RuntimeError(program.log() or "The preview shader did not link.")
        return program

    def _upload(self):
        mesh = self._pending
        if mesh is None or not self._ready:
            return
        self._vao.bind()
        self._vbo.bind()
        vertices = mesh["vertices"]
        self._vbo.allocate(vertices.tobytes(), vertices.nbytes)
        stride = 7 * 4
        self._terrain.bind()
        self._terrain.enableAttributeArray(0)
        self._terrain.setAttributeBuffer(0, GL_FLOAT, 0, 3, stride)
        self._terrain.enableAttributeArray(1)
        self._terrain.setAttributeBuffer(1, GL_FLOAT, 12, 2, stride)
        self._terrain.enableAttributeArray(2)
        self._terrain.setAttributeBuffer(2, GL_FLOAT, 20, 2, stride)
        self._ibo.bind()
        indices = mesh["indices"]
        self._ibo.allocate(indices.tobytes(), indices.nbytes)
        self._index_count = int(indices.size)
        self._vao.release()

        if self._texture is not None:
            self._texture.destroy()
        if self._visibility is not None:
            self._visibility.destroy()
        self._texture = self._colour_texture(mesh["texture"])
        self._visibility = self._value_texture(mesh["visibility"])
        self._fog = mesh["fog"]
        self._mesh = mesh
        self._pending = None

    def _colour_texture(self, rgb):
        height, width = rgb.shape[:2]
        texture = QOpenGLTexture(QOpenGLTexture.Target.Target2D)
        texture.setSize(width, height)
        texture.setFormat(QOpenGLTexture.TextureFormat.RGB8_UNorm)
        texture.allocateStorage()
        texture.setData(QOpenGLTexture.PixelFormat.RGB, QOpenGLTexture.PixelType.UInt8, rgb.tobytes())
        texture.setMinificationFilter(QOpenGLTexture.Filter.LinearMipMapLinear)
        texture.setMagnificationFilter(QOpenGLTexture.Filter.Linear)
        texture.setWrapMode(QOpenGLTexture.WrapMode.ClampToEdge)
        texture.generateMipMaps()
        return texture

    def _value_texture(self, values):
        height, width = values.shape
        packed = np.ascontiguousarray(values.astype(np.float32))
        texture = QOpenGLTexture(QOpenGLTexture.Target.Target2D)
        texture.setSize(width, height)
        texture.setFormat(QOpenGLTexture.TextureFormat.R32F)
        texture.allocateStorage()
        texture.setData(QOpenGLTexture.PixelFormat.Red, QOpenGLTexture.PixelType.Float32,
                        packed.tobytes())
        texture.setMinificationFilter(QOpenGLTexture.Filter.Linear)
        texture.setMagnificationFilter(QOpenGLTexture.Filter.Linear)
        texture.setWrapMode(QOpenGLTexture.WrapMode.ClampToEdge)
        return texture

    def paintGL(self):
        if self._error or not self._ready:
            return
        if self._pending is not None:
            try:
                self._upload()
            except Exception as error:
                self._error = str(error) or type(error).__name__
                self.failed.emit(self._error)
                return
        ratio = self.devicePixelRatio()
        width = max(1, int(self.width() * ratio))
        height = max(1, int(self.height() * ratio))
        self._gl.glViewport(0, 0, width, height)
        self._gl.glClearColor(0.11, 0.13, 0.16, 1.0)
        self._gl.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        self._gl.glDisable(GL_DEPTH_TEST)
        self._sky.bind()
        self._sky.setUniformValue("skyTop", 92.0, 138.0, 190.0)
        self._sky.setUniformValue("skyHorizon", 214.0, 224.0, 232.0)
        self._sky.setUniformValue1f("useRay", 0.0 if self._mesh is None else 1.0)
        if self._mesh is not None:
            forward, right, up = self._axes()
            half = math.tan(math.radians(self.fov) / 2.0)
            self._sky.setUniformValue("rayForward", QVector3D(*map(float, forward)))
            self._sky.setUniformValue("rayRight", QVector3D(*map(float, right * half)))
            self._sky.setUniformValue("rayUp", QVector3D(*map(float, up * half * height / width)))
        self._sky_vao.bind()
        self._gl.glDrawArrays(GL_TRIANGLES, 0, 3)
        self._sky_vao.release()
        self._sky.release()
        if self._mesh is None:
            return
        self._gl.glEnable(GL_DEPTH_TEST)
        mvp = self._mvp(width / height)
        self._terrain.bind()
        self._terrain.setUniformValue("mvp", mvp)
        self._terrain.setUniformValue("eye", QVector3D(*map(float, self.eye)))
        self._terrain.setUniformValue("skyHorizon", 214.0, 224.0, 232.0)
        self._terrain.setUniformValue1f("fog", float(self._fog))
        self._texture.bind(0)
        self._visibility.bind(1)
        self._terrain.setUniformValue1i("tex", 0)
        self._terrain.setUniformValue1i("vis", 1)
        self._vao.bind()
        _draw_elements(self._index_count)
        self._vao.release()
        self._terrain.release()

    def _axes(self):
        from flythrough import camera_axes
        return camera_axes(self.eye, self.aim, self.bank)

    def _mvp(self, aspect):
        eye = QVector3D(*map(float, self.eye))
        aim = QVector3D(*map(float, self.aim))
        view = QMatrix4x4()
        view.lookAt(eye, aim, QVector3D(*map(float, self._axes()[2])))
        half = math.tan(math.radians(self.fov) / 2.0)
        vfov = math.degrees(2.0 * math.atan(half / max(aspect, 1e-3)))
        proj = QMatrix4x4()
        span = float(np.linalg.norm(self.aim - self.eye))
        near = max(0.5, span * 0.002)
        far = max(4000.0, span * 40.0, self._fog * 4.0 if hasattr(self, "_fog") else 4000.0)
        proj.perspective(vfov, max(aspect, 1e-3), near, far)
        return proj * view

    def mousePressEvent(self, event):
        self.setFocus()
        self._press = event.position()
        self.pressed.emit()

    def mouseMoveEvent(self, event):
        if self._press is None:
            return
        delta = event.position() - self._press
        self._press = event.position()
        self.dragged.emit(delta.x(), delta.y())

    def mouseReleaseEvent(self, event):
        self._press = None
        self.released.emit()

    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120.0
        if steps:
            self.wheeled.emit(steps)

    def keyPressEvent(self, event):
        key = event.key()
        if key in (Qt.Key_1, Qt.Key_2, Qt.Key_3, Qt.Key_4, Qt.Key_5):
            self.mode_key.emit(int(event.text() or (key - Qt.Key_0)))
            return
        super().keyPressEvent(event)

    def cleanup_gl(self):
        if not self.isValid():
            return
        self.makeCurrent()
        if getattr(self, "_texture", None) is not None:
            self._texture.destroy()
            self._texture = None
        if getattr(self, "_visibility", None) is not None:
            self._visibility.destroy()
            self._visibility = None
        self.doneCurrent()

    def closeEvent(self, event):
        self.cleanup_gl()
        super().closeEvent(event)
