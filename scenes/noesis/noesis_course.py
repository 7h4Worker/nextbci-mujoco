"""Local MuJoCo preview of the official course with the NextVEP Go2 model."""
import argparse
import asyncio
from concurrent.futures import Future
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
from pathlib import Path
import sys
import tarfile
from threading import Condition, Thread
import time
import xml.etree.ElementTree as ET

import glfw
import mujoco
import numpy as np
from OpenGL import GL
from PIL import Image


ROOT = Path(__file__).resolve().parent
PACKAGE = Path(os.environ["NEXTVEP_NOESIS_COURSE"]).resolve()
MODEL_ARCHIVE = Path(os.environ["NEXTVEP_NOESIS_MODELS"]).resolve()
MODEL_DIR = "vendor/menagerie/unitree_go2/"
sys.path[:0] = [str(PACKAGE / "simulator"), str(PACKAGE / "examples" / "python")]

from bci_client import GatewayClient
from d1_gateway.backends.sim import SimBackend
from d1_gateway.config import load_config
from d1_gateway.core import GatewayCore
from d1_gateway.logger import SessionLogger
from d1_gateway.server import GatewayServer


RAMP_START, RAMP_END, RAMP_TOP = 16.5, 19.5, 0.25
RAMP_SLOPE = math.tan(math.radians(15))
RAMP_RUN = RAMP_TOP / RAMP_SLOPE
STAIR_START, STAIR_TREAD = 21.0, .6
STAIR_SOUTH, STAIR_NORTH = .95, 2.15
STEP_HEIGHTS = (0.10, 0.20, 0.20, 0.10)
STAIR_HEIGHT_CHANGES = (.10, .10, 0, -.10, -.10)
HALF_LENGTH, HALF_WIDTH = .36, .19
FPV_REPORT_DISTANCE = .60
COURSE_SECTIONS = (5, 25.5)
SECTIONS = ((0.8, 0.8, 0), (5.1, 1.1, 0), (25.8, 1.1, 0), (20.5, 1.55, 0))
KEYS = {
    glfw.KEY_W: "FWD", glfw.KEY_S: "BACK", glfw.KEY_A: "TURN_L",
    glfw.KEY_D: "TURN_R", glfw.KEY_Q: "SHIFT_L", glfw.KEY_E: "SHIFT_R",
    glfw.KEY_X: "STOP", glfw.KEY_SPACE: "STOP", glfw.KEY_G: "HELLO",
    glfw.KEY_U: "STAND", glfw.KEY_J: "LIE",
}


def touches_obstacle(x, y, c, s, edge_x, edge_y, obstacle):
    if obstacle["type"] == "circle":
        dx, dy = obstacle["x"]-x, obstacle["y"]-y
        gap_x = max(0, abs(dx*c+dy*s)-HALF_LENGTH)
        gap_y = max(0, abs(-dx*s+dy*c)-HALF_WIDTH)
        return gap_x*gap_x + gap_y*gap_y < obstacle["r"]**2

    hx = (obstacle["x1"]-obstacle["x0"])/2
    hy = (obstacle["y1"]-obstacle["y0"])/2
    dx = obstacle["x0"]+hx-x
    dy = obstacle["y0"]+hy-y
    return (
        abs(dx) < hx+edge_x and abs(dy) < hy+edge_y
        and abs(dx*c+dy*s) < HALF_LENGTH+hx*abs(c)+hy*abs(s)
        and abs(-dx*s+dy*c) < HALF_WIDTH+hx*abs(s)+hy*abs(c)
    )


class PreviewBackend(SimBackend):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.solid_obstacles = [
            obstacle for obstacle in self.arena["obstacles"]
            if not obstacle["label"].startswith(("台阶南沿", "台阶北沿"))
        ]

    def _blocked(self, x, y):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        edge_x = HALF_LENGTH*abs(c)+HALF_WIDTH*abs(s)
        edge_y = HALF_LENGTH*abs(s)+HALF_WIDTH*abs(c)
        if not (edge_x <= x <= self.arena["length"]-edge_x
                and edge_y <= y <= self.arena["width"]-edge_y):
            return True
        return any(touches_obstacle(x, y, c, s, edge_x, edge_y, obstacle)
                   for obstacle in self.solid_obstacles)

    def _advance(self):
        last_pose = self.x, self.y, self.yaw
        super()._advance()
        if self.yaw != last_pose[2] and self._blocked(self.x, self.y):
            self.x, self.y, self.yaw = last_pose
            self.vel[2] = 0.0


def start_preview_gateway(config):
    # Calibrated for the simulator's velocity response and 20 Hz gateway tick.
    for direction, sign in (("TURN_L", 1), ("TURN_R", -1)):
        config["steps"][direction]["yaw"] = sign*math.radians(32.5)
    ready = Future()

    async def serve():
        logger = SessionLogger(None)
        core = GatewayCore(config, PreviewBackend(config), logger)
        server = GatewayServer(core, config)
        stop = asyncio.Event()
        await core.start()
        try:
            await server.start()
            ready.set_result(dict(core=core, loop=asyncio.get_running_loop(), stop_ev=stop))
            await stop.wait()
        finally:
            await server.stop()
            await core.shutdown()
            logger.close()

    def run():
        try:
            asyncio.run(serve())
        except Exception as error:
            if ready.done():
                raise
            ready.set_exception(error)

    thread = Thread(target=run, name="preview-gateway", daemon=True)
    thread.start()
    return ready.result(timeout=8), thread


def vector(*values):
    return " ".join(str(value) for value in values)


def box(world, bounds, base, height, color):
    x0, y0, x1, y1 = bounds
    return ET.SubElement(
        world, "geom", type="box", pos=vector((x0+x1)/2, (y0+y1)/2, base+height/2),
        size=vector((x1-x0)/2, (y1-y0)/2, height/2), rgba=color,
    )


def build_model(arena):
    with tarfile.open(MODEL_ARCHIVE, "r:gz") as source:
        with source.extractfile(MODEL_DIR + "go2.xml") as handle:
            root = ET.fromstring(handle.read())
        assets = {}
        for item in source:
            if item.isfile() and item.name.startswith(MODEL_DIR + "assets/"):
                with source.extractfile(item) as handle:
                    assets[Path(item.name).name] = handle.read()

    root.find("compiler").attrib.pop("meshdir", None)
    world, asset = root.find("worldbody"), root.find("asset")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", fovy="58")
    ET.SubElement(visual, "headlight", ambient=".48 .48 .48", diffuse=".55 .55 .55")
    ET.SubElement(visual, "map", znear=".002", zfar="12")
    ET.SubElement(asset, "texture", name="ground", type="2d", builtin="checker",
                  width="64", height="64", rgb1=".28 .32 .37", rgb2=".32 .36 .41")
    ET.SubElement(asset, "material", name="ground", texture="ground",
                  texrepeat="2 2", texuniform="true")
    ET.SubElement(world, "geom", type="plane", size="0 0 .05", material="ground")
    ET.SubElement(world, "light", directional="true", pos="0 0 5", dir="-.25 -.4 -1")

    width, length = arena["width"], arena["length"]
    section_b, section_c = COURSE_SECTIONS
    for x0, x1, color in ((0, section_b, ".16 .32 .42 1"), (section_b, section_c, ".18 .25 .29 1"),
                          (section_c, length, ".26 .23 .31 1")):
        box(world, (x0, 0, x1, width), 0, .005, color)
    for y in (0, width):
        box(world, (0, y-.018, length, y+.018), 0, .095, ".83 .87 .88 1")
    ET.SubElement(world, "geom", type="cylinder", pos="3.3 1.1 .008",
                  size=".9 .004", rgba=".27 .51 .66 1")
    for bounds, color in (((.2, .2, 1.4, 1.4), ".19 .57 .41 1"),
                          ((23.8, .6, 24.8, 1.6), ".74 .56 .2 1")):
        box(world, bounds, .005, .005, color)

    for obstacle in arena["obstacles"]:
        if obstacle["type"] == "circle":
            ET.SubElement(world, "geom", type="cylinder",
                          pos=vector(obstacle["x"], obstacle["y"], .18),
                          size=vector(obstacle["r"], .18), rgba=".95 .43 .14 1")
            continue
        bounds = tuple(obstacle[key] for key in ("x0", "y0", "x1", "y1"))
        name = obstacle["label"]
        if obstacle.get("target"):
            box(world, bounds, .28, .23, ".94 .72 .24 1")
            box(world, bounds, 0, .28, ".46 .39 .28 1")
        elif "搜救隔板" in name:
            box(world, bounds, 0, 1, ".53 .59 .68 1")
        elif name.startswith(("台阶南沿", "台阶北沿")):
            box(world, bounds, .005, .003, ".66 .78 .8 1")
        else:
            box(world, bounds, 0, .3, ".69 .73 .75 1")

    up = f"0 -.6 0 0 .6 0 {RAMP_RUN} -.6 0 {RAMP_RUN} .6 0 {RAMP_RUN} -.6 .25 {RAMP_RUN} .6 .25"
    down = f"0 -.6 0 0 .6 0 {RAMP_RUN} -.6 0 {RAMP_RUN} .6 0 0 -.6 .25 0 .6 .25"
    for name, x, vertices in (("ramp_up", RAMP_START, up),
                              ("ramp_down", RAMP_END-RAMP_RUN, down)):
        ET.SubElement(asset, "mesh", name=name, vertex=vertices)
        ET.SubElement(world, "geom", type="mesh", mesh=name, pos=vector(x, 1.1, .005),
                      rgba=".64 .49 .25 1")
    box(world, (RAMP_START+RAMP_RUN, .5, RAMP_END-RAMP_RUN, 1.7), .005, RAMP_TOP,
        ".64 .49 .25 1")
    for i, height in enumerate(STEP_HEIGHTS):
        x0 = STAIR_START+i*STAIR_TREAD
        box(world, (x0, STAIR_SOUTH, x0+STAIR_TREAD, STAIR_NORTH), .005, height, ".45 .62 .65 1")

    base = world.find(".//body[@name='base']")
    ET.SubElement(base, "camera", name="first_person", pos=".43 0 .085",
                  xyaxes="0 -1 0 .13 0 1", fovy="78")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets)


def stair_support(x, y):
    if not STAIR_SOUTH <= y <= STAIR_NORTH:
        return 0.0
    return sum(
        delta*min(1, max(0, (x-(STAIR_START+i*STAIR_TREAD)+.07)/.14))
        for i, delta in enumerate(STAIR_HEIGHT_CHANGES)
    )


def surface_height(x, y):
    if .5 < y < 1.7 and RAMP_START <= x <= RAMP_END:
        return min(RAMP_TOP, min(x-RAMP_START, RAMP_END-x)*RAMP_SLOPE)
    return stair_support(x, y)


def place_dog(model, data, pose, status, standing, now):
    x, y, yaw = pose
    height, slope = surface_height(x, y), 0
    if .5 < y < 1.7 and RAMP_START <= x <= RAMP_END:
        if height < RAMP_TOP:
            slope = RAMP_SLOPE if x < (RAMP_START+RAMP_END)/2 else -RAMP_SLOPE
    pitch = -math.atan(slope)*math.cos(yaw)
    if STAIR_START-.4 < x < STAIR_START+len(STEP_HEIGHTS)*STAIR_TREAD+.4:
        dx, dy = .25*math.cos(yaw), .25*math.sin(yaw)
        front, rear = stair_support(x+dx, y+dy), stair_support(x-dx, y-dy)
        height = (front+rear)/2
        pitch = -math.atan2(front-rear, .5)
    c, s = math.cos(yaw/2), math.sin(yaw/2)
    cp, sp = math.cos(pitch/2), math.sin(pitch/2)
    data.qpos[:7] = (x, y, height+(.31 if standing else .16), c*cp, -s*sp, c*sp, s*cp)
    stride = min(1, 3*max(map(abs, status["body_vel"])))
    for leg in range(4):
        phase = now*13 + (math.pi if leg in (1, 2) else 0)
        wave = math.sin(phase)*stride
        if status["hello_active"] and leg == 0:
            wave = -.6 + math.sin(now*16)*.45
        data.qpos[7+3*leg:10+3*leg] = (0, .8+.2*wave, -1.6-.26*wave)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)


def fpv_reference_lines(camera, width, height, pose):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    right = np.cross(camera.forward, camera.up)
    frustum_height = camera.frustum_top-camera.frustum_bottom
    frustum_width = frustum_height*width/height

    def project(distance, lateral):
        forward = HALF_LENGTH+distance
        gx, gy = x+c*forward-s*lateral, y+s*forward+c*lateral
        relative = np.array((gx, gy, surface_height(gx, gy)))-camera.pos
        depth = float(relative @ camera.forward)
        if depth <= camera.frustum_near:
            return None
        scale = camera.frustum_near/depth
        px = width*(.5+(float(relative @ right)*scale-camera.frustum_center)/frustum_width)
        py = height*(float(relative @ camera.up)*scale-camera.frustum_bottom)/frustum_height
        return px, py

    rails = [(project(.42, side), project(1.25, side)) for side in (-HALF_WIDTH, HALF_WIDTH)]
    range_line = [(project(FPV_REPORT_DISTANCE, -HALF_WIDTH), project(FPV_REPORT_DISTANCE, HALF_WIDTH))]
    cx, cy = width/2, height/2
    reticle = [
        ((cx-13, cy), (cx-5, cy)), ((cx+5, cy), (cx+13, cy)),
        ((cx, cy-13), (cx, cy-5)), ((cx, cy+5), (cx, cy+13)),
    ]
    return rails, range_line, reticle


@contextmanager
def screen_overlay(rect):
    GL.glPushAttrib(GL.GL_ENABLE_BIT | GL.GL_LINE_BIT | GL.GL_CURRENT_BIT | GL.GL_COLOR_BUFFER_BIT)
    GL.glDisable(GL.GL_DEPTH_TEST)
    GL.glDisable(GL.GL_LIGHTING)
    GL.glDisable(GL.GL_TEXTURE_2D)
    GL.glEnable(GL.GL_BLEND)
    GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
    GL.glMatrixMode(GL.GL_PROJECTION)
    GL.glPushMatrix()
    GL.glLoadIdentity()
    GL.glOrtho(0, rect.width, 0, rect.height, -1, 1)
    GL.glMatrixMode(GL.GL_MODELVIEW)
    GL.glPushMatrix()
    GL.glLoadIdentity()
    try:
        yield
    finally:
        GL.glPopMatrix()
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glPopMatrix()
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glPopAttrib()


def draw_fpv_reference(scene, rect, pose):
    camera = mujoco.mjv_averageCamera(scene.camera[0], scene.camera[1])
    rails, range_line, reticle = fpv_reference_lines(camera, rect.width, rect.height, pose)
    groups = ((rails, (.39, .96, .90, .92)), (range_line, (1, .74, .27, .94)),
              (reticle, (.96, 1, 1, .95)))
    with screen_overlay(rect):
        for thickness, outline in ((4, True), (2, False)):
            GL.glLineWidth(thickness)
            GL.glBegin(GL.GL_LINES)
            for lines, color in groups:
                GL.glColor4f(*((.04, .08, .10, .82) if outline else color))
                for start, end in lines:
                    if start is not None and end is not None:
                        GL.glVertex2f(*start)
                        GL.glVertex2f(*end)
            GL.glEnd()


def draw_course_map(rect, context, arena, pose):
    # Enlarge the lateral dimension so lane changes remain legible at video resolution.
    width = min(rect.width * .28, 320)
    height = min(rect.height * .15, 96)
    right = rect.width * .978
    bottom = rect.height * .105
    left, top = right-width, bottom+height
    track_left, track_right = left+10, right-10
    track_bottom, track_top = bottom+16, top-29
    length, lane_width = arena["length"], arena["width"]

    def project(x, y):
        return (track_left + x/length * (track_right-track_left),
                track_bottom + y/lane_width * (track_top-track_bottom))

    def quad(x0, y0, x1, y1, color):
        GL.glColor4f(*color)
        GL.glVertex2f(x0, y0)
        GL.glVertex2f(x1, y0)
        GL.glVertex2f(x1, y1)
        GL.glVertex2f(x0, y1)

    x, y, yaw = pose
    distance = min(max(x, 0), length)
    marker_x, marker_y = project(distance, y)
    with screen_overlay(rect):
        GL.glBegin(GL.GL_QUADS)
        quad(left, bottom, right, top, (.04, .07, .10, .90))
        section_edges = (0, *COURSE_SECTIONS, length)
        section_colors = ((.17, .31, .38, 1), (.18, .26, .31, 1), (.29, .25, .37, 1))
        for x0, x1, color in zip(section_edges, section_edges[1:], section_colors):
            start, _ = project(x0, 0)
            end, _ = project(x1, 0)
            quad(start, track_bottom, end, track_top, color)

        for zone in arena["zones"]:
            if zone["type"] == "rect" and zone["x0"] < COURSE_SECTIONS[1]:
                zx0, zy0 = project(zone["x0"], zone["y0"])
                zx1, zy1 = project(zone["x1"], zone["y1"])
                quad(zx0, zy0, zx1, zy1, (.47, .59, .60, 1))

        for obstacle in arena["obstacles"]:
            if obstacle.get("target"):
                continue
            if obstacle["type"] == "circle":
                ox, oy = project(obstacle["x"], obstacle["y"])
                quad(ox-2, oy-2, ox+2, oy+2, (.98, .63, .30, 1))
            else:
                ox0, oy0 = project(obstacle["x0"], obstacle["y0"])
                ox1, oy1 = project(obstacle["x1"], obstacle["y1"])
                quad(ox0, oy0, max(ox1, ox0+1), max(oy1, oy0+1), (.60, .69, .72, 1))

        for checkpoint in arena["checkpoints"]:
            mark, _ = project(checkpoint["x"], checkpoint["y"])
            quad(mark-1, track_bottom, mark+1, track_top, (.35, .70, .67, .9))
        quad(track_left, bottom+8, track_right, bottom+11, (.22, .32, .36, 1))
        quad(track_left, bottom+8, marker_x, bottom+11, (.38, .92, .84, 1))
        GL.glEnd()

        c, s = math.cos(yaw), math.sin(yaw)
        for scale, color in ((1.35, (.04, .09, .10, 1)), (1, (.57, 1, .92, 1))):
            GL.glBegin(GL.GL_TRIANGLES)
            GL.glColor4f(*color)
            for forward, side in ((7, 0), (-5, 4), (-5, -4)):
                GL.glVertex2f(marker_x+scale*(forward*c-side*s), marker_y+scale*(forward*s+side*c))
            GL.glEnd()

    mujoco.mjr_text(mujoco.mjtFont.mjFONT_NORMAL, f"COURSE     {distance:.1f} / {length:g} m",
                    context, (left+10)/rect.width, (top-23)/rect.height, .91, .96, .98)


class CameraFeed:
    def __init__(self, port):
        self.changed = Condition()
        self.frame = None
        self.version = 0
        self.closed = False
        feed = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                path = self.path.partition("?")[0]
                if path == "/health":
                    payload = json.dumps({"service": "robodog-noesis", "frames": feed.version,
                                          "pid": os.getpid()}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                if path == "/camera/frame.jpg":
                    with feed.changed:
                        jpeg = feed.frame
                    if jpeg is None:
                        self.send_error(503)
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpeg)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(jpeg)
                    return
                if path != "/camera/mjpeg":
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                version = 0
                try:
                    while not feed.closed:
                        with feed.changed:
                            feed.changed.wait_for(lambda: feed.closed or feed.version != version)
                            if feed.closed:
                                break
                            jpeg, version = feed.frame, feed.version
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                except (ConnectionError, OSError):
                    pass

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.worker = Thread(target=self.server.serve_forever, daemon=True)
        self.worker.start()

    def publish(self, pixels):
        buf = io.BytesIO()
        Image.fromarray(pixels[::-1]).save(buf, format="JPEG", quality=80)
        with self.changed:
            self.frame = buf.getvalue()
            self.version += 1
            self.changed.notify_all()

    def close(self):
        with self.changed:
            self.closed = True
            self.changed.notify_all()
        self.server.shutdown()
        self.server.server_close()
        self.worker.join(timeout=2)


def preview(model, holder, cfg, seconds, first_person, video_port):
    if not glfw.init():
        raise RuntimeError("GLFW initialization failed")
    if video_port:
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
    window = glfw.create_window(960 if video_port else 1400, 540 if video_port else 850,
                                "BCI DevLink - MuJoCo 3D Course", None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("GLFW window creation failed")
    glfw.make_context_current(window)
    glfw.swap_interval(1)
    core = holder["core"]
    scene = mujoco.MjvScene(model, maxgeom=1500)
    context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
    feed = None
    if video_port:
        mujoco.mjr_resizeOffscreen(960, 540, context)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, context)
        feed = CameraFeed(video_port)
        pixels = np.empty((540, 960, 3), dtype=np.uint8)
    camera = mujoco.MjvCamera()
    camera.fixedcamid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "first_person")
    option, data = mujoco.MjvOption(), mujoco.MjData(model)
    option.geomgroup[3] = 0
    scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
    scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
    view = 1 if first_person or video_port else 0
    team = cfg["sim"]["auto_team"]
    client = GatewayClient("127.0.0.1", cfg["server"]["team_port"], team, cfg["teams"][team]["token"])

    def on_key(window, key, _scancode, action, _mods):
        nonlocal view
        if action != glfw.PRESS:
            return
        if key in KEYS:
            client._seq = max(client._seq, time.time_ns() // 1_000_000)
            client.send(KEYS[key], wait_reply=False)
            return
        if key == glfw.KEY_TAB:
            view = (view+1) % 3
        elif glfw.KEY_1 <= key <= glfw.KEY_4:
            pose = SECTIONS[key-glfw.KEY_1]
            event = {"token": cfg["admin_token"], "op": "sim_reset", "pose": pose, "stand": True}
            asyncio.run_coroutine_threadsafe(core.handle_admin(event), holder["loop"])
        elif key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)

    glfw.set_key_callback(window, on_key)
    started = interval = time.perf_counter()
    frames = 0
    fps = 0.0
    log_frame_rate = True
    try:
        while not glfw.window_should_close(window):
            glfw.poll_events()
            now = time.perf_counter()
            if seconds and now-started >= seconds:
                break
            pose = core.backend.pose()
            state = core.state
            extra = core.backend.extra_status()
            place_dog(model, data, pose, extra, state not in ("LYING", "PASSIVE"), now)
            x, y, yaw = pose
            if view == 1:
                camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
            else:
                camera.type = mujoco.mjtCamera.mjCAMERA_FREE
                camera.lookat[:] = (x+math.cos(yaw)*.9, y+math.sin(yaw)*.9, data.qpos[2]-.10)
                camera.distance, camera.azimuth, camera.elevation = 4.9, math.degrees(yaw), -24
                if view == 2:
                    camera.lookat[:] = (18, 1.1, 0)
                    camera.distance, camera.azimuth, camera.elevation = 33, 90, -77
            width, height = (960, 540) if feed else glfw.get_framebuffer_size(window)
            if not width or not height:
                glfw.wait_events_timeout(.05)
                continue
            rect = mujoco.MjrRect(0, 0, width, height)
            mujoco.mjv_updateScene(model, data, option, None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene)
            mujoco.mjr_render(rect, scene, context)
            if view == 1:
                draw_fpv_reference(scene, rect, pose)
                draw_course_map(rect, context, core.backend.arena, pose)
            if feed:
                mujoco.mjr_readPixels(pixels, None, rect, context)
                feed.publish(pixels)
                time.sleep(max(0, 1/24-(time.perf_counter()-now)))
                continue
            if view == 1:
                mujoco.mjr_overlay(
                    mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPRIGHT, rect,
                    f"Cyan rails: {2*HALF_WIDTH:.2f} m body width",
                    f"Amber line: {FPV_REPORT_DISTANCE:.2f} m ahead of nose", context,
                )
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                               rect, f"MuJoCo | {('Chase', 'First person', 'Overview')[view]} | {fps:.0f} fps",
                               f"{state} | x {x:.2f} m | y {y:.2f} m | heading {math.degrees(yaw):.0f} deg", context)
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                               rect, "W/S move  A/D turn 30 deg  Q/E sidestep  SPACE stop",
                               "TAB camera  1/2/3 sections  4 stairs  G greet  U/J stand/lie  ESC close", context)
            glfw.swap_buffers(window)
            frames += 1
            if now-interval >= 1:
                fps = frames/(now-interval)
                frames, interval = 0, now
                if seconds or (log_frame_rate and now-started >= 3):
                    print(f"Rendered {fps:.1f} fps", flush=True)
                    log_frame_rate = False
    finally:
        client.close()
        if feed:
            feed.close()
        context.free()
        glfw.destroy_window(window)
        glfw.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--seconds", type=float, default=0, help="Close after this many seconds.")
    parser.add_argument("--first-person", action="store_true")
    parser.add_argument("--video-port", type=int, help="Serve the first-person MJPEG stream without a window.")
    args = parser.parse_args()
    config = load_config(str(PACKAGE / "simulator/config/gateway.practice.json"))
    config["server"].update(team_bind="127.0.0.1", team_port=args.port,
                            admin_port=args.port+1, status_port=args.port+2)
    holder, thread = start_preview_gateway(config)
    try:
        model = build_model(holder["core"].backend.arena)
        print(f"MuJoCo {mujoco.__version__}; Go2 model; UDP {args.port}; {model.ngeom} geoms",
              flush=True)
        preview(model, holder, config, args.seconds, args.first_person, args.video_port)
    finally:
        holder["loop"].call_soon_threadsafe(holder["stop_ev"].set)
        thread.join(timeout=3)


if __name__ == "__main__":
    main()
