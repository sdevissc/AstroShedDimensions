"""
AstroShed — Minimum Size Estimator
Computes the minimum observatory shed dimensions for a GEM telescope.

Requirements:
    pip install pyvistaqt PyQt5 pyvista numpy matplotlib

Usage:
    python gem_envelope.py

Horizon file format (simple text, one point per line):
    az_deg  alt_deg
    0       15
    45      8
    90      5
    ...
    355     18
    (azimuth 0=N, 90=E, 180=S, 270=W)
"""

import sys
import os
import numpy as np

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGroupBox, QLabel, QSlider, QPushButton, QSizePolicy,
    QScrollArea, QFrame, QFileDialog, QMessageBox
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QPalette, QColor

import pyvista as pv
from pyvistaqt import QtInteractor

import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

# ─────────────────────────────────────────────────────────────────
# Default parameters
# ─────────────────────────────────────────────────────────────────
DEFAULTS = dict(
    lat_deg        = 46.2,
    pier_h         = 1000,
    meridian_limit = 45,
    pa_len       = 280,
    dec_arm      = 350,
    cw_shaft     = 495,
    cw_diam      = 250,
    cw_pos       = 65,
    tube_len     = 2000,
    tube_diam    = 560,
    balance      = 1333,
    alt_min      = 20,
    margin       = 200,
    ha_steps     = 48,
    dec_steps    = 32,
    pose_ha_deg  = -30,
    pose_dec_deg = 46,
    wall_n       = 0,
    wall_s       = 0,
    wall_e       = 0,
    wall_w       = 0,
)

# ─────────────────────────────────────────────────────────────────
# Horizon profile
# ─────────────────────────────────────────────────────────────────
class HorizonProfile:
    """
    Piecewise-linear horizon: alt_min as function of azimuth.
    Azimuth: 0=N, 90=E, 180=S, 270=W (degrees).
    Falls back to a flat horizon at alt_min if no file is loaded.
    """
    def __init__(self, flat_alt=20.):
        self.flat_alt = flat_alt
        self.az_pts   = None   # np array degrees 0..360
        self.alt_pts  = None   # np array degrees

    def set_flat(self, alt):
        self.flat_alt = alt
        self.az_pts   = None
        self.alt_pts  = None

    def load_file(self, path):
        pts = []
        with open(path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        pts.append((float(parts[0]), float(parts[1])))
                    except ValueError:
                        continue
        if len(pts) < 2:
            raise ValueError("Horizon file must have at least 2 points.")
        pts.sort(key=lambda x: x[0])
        self.az_pts  = np.array([p[0] for p in pts])
        self.alt_pts = np.array([p[1] for p in pts])
        # Ensure 0 and 360 are covered for wrap-around interpolation
        if self.az_pts[0] > 0:
            self.az_pts  = np.concatenate([[0.],         self.az_pts])
            self.alt_pts = np.concatenate([[self.alt_pts[-1]], self.alt_pts])
        if self.az_pts[-1] < 360:
            self.az_pts  = np.concatenate([self.az_pts,  [360.]])
            self.alt_pts = np.concatenate([self.alt_pts, [self.alt_pts[0]]])

    def min_alt(self, az_deg):
        """Return minimum altitude at given azimuth (scalar or array)."""
        az_deg = np.asarray(az_deg) % 360.
        if self.az_pts is None:
            return np.full_like(az_deg, self.flat_alt, dtype=float) \
                   if az_deg.ndim > 0 else float(self.flat_alt)
        return np.interp(az_deg, self.az_pts, self.alt_pts)

    def is_flat(self):
        return self.az_pts is None

    def get_points(self):
        if self.az_pts is None:
            return np.array([0.,360.]), np.array([self.flat_alt, self.flat_alt])
        return self.az_pts, self.alt_pts


# ─────────────────────────────────────────────────────────────────
# Kinematics
# ─────────────────────────────────────────────────────────────────
def norm(v):
    v = np.asarray(v, dtype=float)
    l = np.linalg.norm(v)
    return v/l if l > 1e-12 else np.array([0.,0.,1.])

def rodrigues(v, k, a):
    v, k = np.asarray(v, float), np.asarray(k, float)
    c, s = np.cos(a), np.sin(a)
    return v*c + np.cross(k,v)*s + k*np.dot(k,v)*(1-c)

def get_frame(lat, ha, dec):
    # World: X=East, Y=North, Z=Up
    # HA convention: 0=South(meridian/CW-down), 90=West, 180=North(CW-up), 270=East
    # Rotation is clockwise when viewed from pole (negative direction around pAxis)
    pAxis  = norm([0., np.cos(lat), np.sin(lat)])
    dAxis  = norm(rodrigues([1.,0.,0.], pAxis, -ha))   # negative = clockwise S->W->N->E
    tAxis0 = norm(np.cross(dAxis, pAxis))               # tube direction at dec=0
    tAxis  = norm(rodrigues(tAxis0, dAxis, -dec))       # dec rotation
    rAxis  = norm(np.cross(tAxis, dAxis))
    return pAxis, dAxis, tAxis, rAxis

def junction_w(lat, pa, mh):
    p = norm([0., np.cos(lat), np.sin(lat)])
    return np.array([0.,0.,float(mh)]) + p*pa

def tube_center_w(lat, pa, da, ha, dec, mh, td):
    _, dAxis,_,_ = get_frame(lat, ha, dec)
    J = junction_w(lat, pa, mh)
    return J + dAxis*da + dAxis*(td/2.)

def tube_pt_w(tx, ry, rz, lat, pa, da, ha, dec, mh, td):
    _, dAxis, tAxis, rAxis = get_frame(lat, ha, dec)
    C = tube_center_w(lat, pa, da, ha, dec, mh, td)
    return C + tAxis*tx + dAxis*ry + rAxis*rz

def dec_pt_w(offset, lat, pa, ha, mh):
    _, dAxis,_,_ = get_frame(lat, ha, 0.)
    return junction_w(lat, pa, mh) + dAxis*offset

def compute_altitude(ha_deg, dec_deg, lat_deg):
    ha  = np.radians(ha_deg)
    dec = np.radians(dec_deg)
    lat = np.radians(lat_deg)
    sin_alt = np.sin(lat)*np.sin(dec) + np.cos(lat)*np.cos(dec)*np.cos(ha)
    return np.degrees(np.arcsin(np.clip(sin_alt, -1., 1.)))

def compute_azimuth(ha_deg, dec_deg, lat_deg):
    ha  = np.radians(ha_deg)
    dec = np.radians(dec_deg)
    lat = np.radians(lat_deg)
    alt_rad = np.arcsin(np.clip(
        np.sin(lat)*np.sin(dec)+np.cos(lat)*np.cos(dec)*np.cos(ha),-1.,1.))
    sin_az = -np.sin(ha)*np.cos(dec)
    cos_az = np.sin(dec) - np.sin(lat)*np.sin(alt_rad)
    return np.degrees(np.arctan2(sin_az, cos_az)) % 360.

def alt_ok(ha, dec, lat, horizon):
    ha_deg  = np.degrees(ha)
    dec_deg = np.degrees(dec)
    lat_deg = np.degrees(lat)
    alt = compute_altitude(ha_deg, dec_deg, lat_deg)
    az  = compute_azimuth(ha_deg, dec_deg, lat_deg)
    return alt >= horizon.min_alt(az)

def cw_up_ok(ha, meridian_limit_deg):
    # Forbidden zone: CW-up side, -(180-ml) <= HA <= -ml
    # i.e. the mount is on the CW-up side of the meridian but hasn't
    # tracked far enough past it to be in the allowed post-flip range.
    ha_deg = np.degrees(ha)
    ml = float(meridian_limit_deg)
    lo = -(180.0 - ml)   # e.g. -135 for ml=45
    hi = -ml             # e.g.  -45 for ml=45
    return not (lo <= ha_deg <= hi)

# ─────────────────────────────────────────────────────────────────
# Geometry builders
# ─────────────────────────────────────────────────────────────────
def make_cylinder(A, B, r, res=16):
    A, B = np.asarray(A,float), np.asarray(B,float)
    d = B-A; l = np.linalg.norm(d)
    if l < 0.5: return None
    return pv.Cylinder(center=(A+B)/2., direction=d,
                       radius=float(r), height=float(l),
                       resolution=res, capping=True)

def build_mount_meshes(p):
    lat = np.radians(float(p['lat_deg']))
    mh  = float(p['pier_h']);  pa = float(p['pa_len']); da = float(p['dec_arm'])
    sl  = float(p['cw_shaft']); cd = float(p['cw_diam']); cp = float(p['cw_pos'])/100.
    tl  = float(p['tube_len']); td = float(p['tube_diam']); bal = float(p['balance'])
    ha  = np.radians(float(p['pose_ha_deg']))
    dec = np.radians(float(p['pose_dec_deg']))

    J   = junction_w(lat, pa, mh)
    _,dA,tA,_  = get_frame(lat, ha, dec)
    _,dA0,_,_  = get_frame(lat, ha, 0.)
    dec_tip = J + dA*da
    C       = dec_tip + dA*(td/2.)
    tF = C + tA*bal;  tR = C - tA*(tl-bal)
    cP = dec_pt_w(-sl, lat, pa, ha, mh)
    cwC= dec_pt_w(-sl*cp, lat, pa, ha, mh)

    return [
        (make_cylinder([0,0,0],[0,0,mh], 55,20), '#888888', 1.0),
        (make_cylinder([0,0,mh], J,      48,16), '#dd7722', 1.0),
        (make_cylinder(J, dec_tip,       28,14), '#4488dd', 1.0),
        (make_cylinder(J, cP,            28,14), '#4488dd', 1.0),
        (make_cylinder(tR, tF,  td/2.,   32),    '#44aaee', 0.82),
        (pv.Cylinder(center=cwC, direction=-dA0,
                     radius=cd/2., height=cd*0.32,
                     resolution=24, capping=True),  '#ddbb33', 1.0),
    ]

def build_envelope(p, horizon):
    lat_deg = float(p['lat_deg'])
    lat = np.radians(lat_deg)
    mh  = float(p['pier_h']);  pa = float(p['pa_len']); da = float(p['dec_arm'])
    tl  = float(p['tube_len']); td = float(p['tube_diam']); bal = float(p['balance'])
    nha = int(p['ha_steps']);  ndec = int(p['dec_steps'])

    r, N = td/2., 10
    spts = []
    for i in range(N):
        phi = i*2*np.pi/N
        ry, rz = r*np.cos(phi), r*np.sin(phi)
        for tx in [bal, bal/2., 0., -(tl-bal)/2., -(tl-bal)]:
            spts.append((tx, ry, rz))

    # Full 360° DEC range to cover both normal and flipped (meridian flip) orientations
    dec_uniform = [-np.pi + id_*2*np.pi/ndec for id_ in range(ndec+1)]
    dec_special = [-np.pi, -np.pi/2, 0., np.pi/2, np.pi,
                   np.radians(lat_deg), np.radians(lat_deg-90.),
                   np.radians(lat_deg+90.)]
    dec_all = sorted(set([round(d,6) for d in dec_uniform+dec_special]))

    ha_uniform = [-np.pi + ih*2*np.pi/nha for ih in range(nha)]
    ha_special = [0., np.pi/2, -np.pi/2, np.pi, -np.pi]
    ha_all = sorted(set([round(h,6) for h in ha_uniform+ha_special]))

    LONG    = 20000.   # extended tube length for wall intersection (20 m)
    N_RIM   = 36       # points around rim for wall intersection ellipse
    cloud   = []
    poses   = []       # (C, tAxis, rAxis, r) per valid pose for wall computation

    for ha in ha_all:
        for dec in dec_all:
            if not alt_ok(ha, dec, lat, horizon):
                continue
            if not cw_up_ok(ha, float(p.get('meridian_limit', 45))):
                continue
            _, dAxis, tAxis, rAxis = get_frame(lat, ha, dec)
            J = junction_w(lat, pa, mh)
            C = J + dAxis*da + dAxis*(td/2.)
            for tx, ry, rz in spts:
                w = C + tAxis*tx + dAxis*ry + rAxis*rz
                if np.all(np.isfinite(w)):
                    cloud.append(w)
            poses.append((C, tAxis, rAxis, td/2.))

    cloud_arr = np.array(cloud, dtype=float) if cloud else np.zeros((0,3))
    return cloud_arr, poses

def compute_shed(cloud, margin, poses=None, wall_offsets=None):
    if len(cloud)==0: return None
    m  = float(margin)
    ex = cloud[:,0].max(); wx = cloud[:,0].min()
    ny = cloud[:,1].max(); sy = cloud[:,1].min()

    # Apply per-wall offsets (positive = move wall outward from pier centre)
    wo = wall_offsets or {}
    ex_w = ex + m + float(wo.get('wall_e', 0))
    wx_w = wx - m - float(wo.get('wall_w', 0))
    ny_w = ny + m + float(wo.get('wall_n', 0))
    sy_w = sy - m - float(wo.get('wall_s', 0))

    # Wall height: extend each pose tube to 20 m, intersect with wall planes,
    # record the minimum Z of each ellipse intersection.
    # Wall height = minimum across all poses (most constraining intersection).
    LONG  = 20000.
    N_ELL = 72
    phi     = np.linspace(0, 2*np.pi, N_ELL, endpoint=False)
    cos_phi = np.cos(phi); sin_phi = np.sin(phi)
    walls   = [(0, ex_w), (0, wx_w), (1, ny_w), (1, sy_w)]

    wall_h = None
    if poses:
        for C, tAxis, rAxis, r in poses:
            dAxis2 = np.cross(tAxis, rAxis)
            for axis, wall_val in walls:
                ta = tAxis[axis]
                if abs(ta) < 1e-9:
                    continue
                rim    = r * (rAxis[axis]*cos_phi + dAxis2[axis]*sin_phi)
                t_vals = (wall_val - C[axis] - rim) / ta
                valid  = t_vals > 0
                if not valid.any():
                    continue
                z_vals = C[2] + tAxis[2]*t_vals + r*(rAxis[2]*cos_phi + dAxis2[2]*sin_phi)
                z_min  = z_vals[valid].min()
                if z_min > 0:
                    wall_h = z_min if wall_h is None else min(wall_h, z_min)

    if wall_h is None:
        tol = m + 50
        near_ew = (cloud[:,0] >= ex-tol) | (cloud[:,0] <= wx+tol)
        near_ns = (cloud[:,1] >= ny-tol) | (cloud[:,1] <= sy+tol)
        wall_pts = cloud[near_ew | near_ns]
        wall_h = wall_pts[:,2].max() if len(wall_pts) > 0 else cloud[:,2].max()

    return dict(
        ex=ex_w, wx=wx_w, ny=ny_w, sy=sy_w,
        hz=wall_h,
        ew=ex_w-wx_w, ns=ny_w-sy_w,
        h=wall_h,
        eMax=ex, wMax=-wx,
    )

def shed_wireframe(box):
    ex,wx = box['ex'],box['wx']; ny,sy = box['ny'],box['sy']; hz=box['hz']
    pts = np.array([[ex,ny,0],[wx,ny,0],[wx,sy,0],[ex,sy,0],
                    [ex,ny,hz],[wx,ny,hz],[wx,sy,hz],[ex,sy,hz]],float)
    lines=[]
    for a,b in [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],
                [0,4],[1,5],[2,6],[3,7]]:
        lines+=[2,a,b]
    m=pv.PolyData(); m.points=pts; m.lines=np.array(lines)
    return m

# ─────────────────────────────────────────────────────────────────
# Horizon plot widget — interactive matplotlib canvas
# Click and drag to sculpt the horizon profile directly
# ─────────────────────────────────────────────────────────────────
class HorizonCanvas(FigureCanvas):
    # Signal emitted whenever the horizon is changed by the user
    horizon_changed = pyqtSignal(object)   # emits the HorizonProfile

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(3.5, 2.0), facecolor='#0e0e1a')
        super().__init__(self.fig)
        self.setParent(parent)
        self.ax = self.fig.add_subplot(111)
        self._style_axes()
        self.fig.tight_layout(pad=0.5)

        self.horizon   = None   # reference to the HorizonProfile
        self._dragging = False
        self._ensure_editable_grid()   # 1° resolution editable grid

        # Connect matplotlib mouse events
        self.mpl_connect('button_press_event',   self._on_press)
        self.mpl_connect('motion_notify_event',  self._on_motion)
        self.mpl_connect('button_release_event', self._on_release)

        # Cursor hint
        self.setToolTip("Click and drag to set horizon altitude at each azimuth")

    def _style_axes(self):
        ax = self.ax
        ax.set_facecolor('#0a0a18')
        ax.tick_params(colors='#888888', labelsize=8)
        for sp in ax.spines.values():
            sp.set_color('#333355')
        ax.set_xlabel('Azimuth', color='#888888', fontsize=8)
        ax.set_ylabel('Alt (°)', color='#888888', fontsize=8)
        ax.set_xlim(0, 360)
        ax.set_ylim(0, 90)
        ax.set_xticks([0, 90, 180, 270, 360])
        ax.set_xticklabels(['N', 'E', 'S', 'W', 'N'], color='#888888', fontsize=8)
        ax.grid(True, color='#1a1a33', linewidth=0.5)

    def _ensure_editable_grid(self):
        # Internal editable representation: 360 points at 1° spacing
        self._az_grid  = np.arange(0, 361, 1, dtype=float)   # 0..360
        self._alt_grid = np.zeros(361, dtype=float)           # initialised flat

    def set_horizon(self, horizon):
        self.horizon = horizon
        # Sync editable grid from horizon
        az, alt = horizon.get_points()
        self._alt_grid = np.interp(self._az_grid, az, alt,
                                   period=360)
        self._redraw()

    def _apply_to_horizon(self):
        if self.horizon is None:
            return
        # Downsample to ~72 points (every 5°) to keep it clean
        az_sparse  = np.arange(0, 361, 5, dtype=float)
        alt_sparse = np.interp(az_sparse, self._az_grid, self._alt_grid)
        self.horizon.az_pts  = az_sparse
        self.horizon.alt_pts = alt_sparse
        self.horizon_changed.emit(self.horizon)

    def _canvas_to_data(self, event):
        if event.xdata is None or event.ydata is None:
            return None, None
        az  = np.clip(event.xdata, 0, 360)
        alt = np.clip(event.ydata, 0, 90)
        return az, alt

    def _paint_point(self, az, alt, radius=4.):
        # Paint a smooth brush stroke: raise/lower alts within radius degrees
        daz = self._az_grid - az
        # wrap-around distance
        daz = np.where(daz >  180, daz - 360, daz)
        daz = np.where(daz < -180, daz + 360, daz)
        mask = np.abs(daz) <= radius
        # Smooth falloff within brush radius
        weight = np.cos(np.where(mask, daz/radius * np.pi/2, np.pi/2))**2
        # Blend new altitude with existing using weight
        self._alt_grid = np.where(
            mask,
            self._alt_grid * (1 - weight) + alt * weight,
            self._alt_grid
        )

    def _on_press(self, event):
        if event.inaxes != self.ax: return
        az, alt = self._canvas_to_data(event)
        if az is None: return
        self._dragging = True
        self._paint_point(az, alt)
        self._redraw()

    def _on_motion(self, event):
        if not self._dragging: return
        if event.inaxes != self.ax: return
        az, alt = self._canvas_to_data(event)
        if az is None: return
        self._paint_point(az, alt)
        self._redraw()

    def _on_release(self, event):
        if not self._dragging: return
        self._dragging = False
        self._apply_to_horizon()

    def _redraw(self):
        self.ax.clear()
        self._style_axes()

        # Shaded obstruction zone
        self.ax.fill_between(self._az_grid, 0, self._alt_grid,
                             alpha=0.35, color='#884422')
        # Horizon curve
        self.ax.plot(self._az_grid, self._alt_grid,
                     color='#ff8844', linewidth=1.5)

        # Current alt readout line at dragging position (if dragging)
        self.ax.set_xlim(0, 360)
        self.ax.set_ylim(0, 90)
        self.ax.set_xticks([0, 90, 180, 270, 360])
        self.ax.set_xticklabels(['N','E','S','W','N'],
                                 color='#888888', fontsize=8)
        self.fig.tight_layout(pad=0.5)
        self.draw()

    def update_profile(self, horizon, alt_min_flat):
        # Called externally (file load, flat reset, slider change)
        self.set_horizon(horizon)

# ─────────────────────────────────────────────────────────────────
# Background worker
# ─────────────────────────────────────────────────────────────────
class EnvelopeWorker(QThread):
    finished = pyqtSignal(object, object)

    def __init__(self, p, horizon):
        super().__init__()
        self.p       = p.copy()
        self.horizon = horizon

    def run(self):
        cloud, poses = build_envelope(self.p, self.horizon)
        wo = {k: self.p.get(k, 0) for k in ('wall_n','wall_s','wall_e','wall_w')}
        box          = compute_shed(cloud, self.p['margin'], poses, wo)
        self.finished.emit(cloud, box)

# ─────────────────────────────────────────────────────────────────
# Labelled slider
# ─────────────────────────────────────────────────────────────────
class LabelledSlider(QWidget):
    def __init__(self, label, vmin, vmax, value, decimals=0, scale=1.0, parent=None):
        super().__init__(parent)
        self.scale    = scale
        self.decimals = decimals
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0,1,0,1)
        layout.setSpacing(4)

        self.name_lbl = QLabel(label)
        self.name_lbl.setFixedWidth(140)
        self.name_lbl.setStyleSheet("color:#cccccc; font-size:11px;")

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimum(int(vmin/scale))
        self.slider.setMaximum(int(vmax/scale))
        self.slider.setValue(int(value/scale))
        self.slider.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self.val_lbl = QLabel(self._fmt(value))
        self.val_lbl.setMinimumWidth(55)
        self.val_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.val_lbl.setStyleSheet("color:#ffffff; font-size:11px; font-weight:bold;")

        layout.addWidget(self.name_lbl)
        layout.addWidget(self.slider)
        layout.addWidget(self.val_lbl)
        self.slider.valueChanged.connect(self._on_change)

    def _fmt(self, v):
        return "{:.{}f}".format(v, self.decimals)

    def _on_change(self, int_val):
        self.val_lbl.setText(self._fmt(int_val * self.scale))

    def value(self):
        return self.slider.value() * self.scale

    def connect(self, callback):
        self.slider.valueChanged.connect(lambda _: callback(self.value()))

# ─────────────────────────────────────────────────────────────────
# Main window
# ─────────────────────────────────────────────────────────────────
class GEMWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AstroShed — Minimum Size Estimator")
        self.resize(1400, 900)
        self.p        = DEFAULTS.copy()
        self.cloud    = np.zeros((0,3))
        self.box      = None
        self.horizon  = HorizonProfile(flat_alt=float(self.p['alt_min']))
        self.pose_actors = []
        self.env_actors  = []
        self.worker      = None
        self._build_ui()
        self._setup_scene()
        self._init_mount()
        self._update_alt_label()
        self._update_horizon_plot()
        self._compute_envelope()

    def _build_ui(self):
        # ── Menu bar ──────────────────────────────────────────
        menubar = self.menuBar()
        menubar.setStyleSheet(
            "QMenuBar{background:#12121e;color:#aaaacc;font-size:12px;}"
            "QMenuBar::item:selected{background:#224488;}"
            "QMenu{background:#1a1a2a;color:#ccccee;border:1px solid #334;}"
            "QMenu::item:selected{background:#224488;}")
        help_menu = menubar.addMenu("Help")
        act_manual = help_menu.addAction("User manual…")
        act_manual.triggered.connect(self._show_manual)

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0,0,0,0)
        root.setSpacing(0)

        # ── Left panel ────────────────────────────────────────
        panel = QWidget()
        panel.setFixedWidth(420)
        panel.setMaximumWidth(420)
        panel.setStyleSheet("background:#1a1a2a;")
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(8,8,8,8)
        panel_layout.setSpacing(6)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet("background:#1a1a2a; border:none;")
        scroll_content = QWidget()
        scroll_content.setStyleSheet("background:#1a1a2a;")
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setContentsMargins(0,0,0,0)
        scroll_layout.setSpacing(6)
        scroll.setWidget(scroll_content)

        # ── Right side: 3D view on top, horizon panel below ───
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0,0,0,0)
        right_layout.setSpacing(0)

        GRP_STYLE = """
            QGroupBox {
                color:#aaaacc; font-size:12px; font-weight:bold;
                border:1px solid #334; border-radius:4px;
                margin-top:8px; padding-top:6px; background:#16162a;
            }
            QGroupBox::title { subcontrol-origin:margin; left:8px; }
        """

        def group(title, sliders_def):
            gb = QGroupBox(title)
            gb.setStyleSheet(GRP_STYLE)
            vb = QVBoxLayout(gb)
            vb.setSpacing(2); vb.setContentsMargins(4,6,4,4)
            widgets = {}
            for key,label,vmin,vmax,val,dec,scale in sliders_def:
                sl = LabelledSlider(label, vmin, vmax, val, dec, scale)
                vb.addWidget(sl)
                widgets[key] = sl
            return gb, widgets

        self.sliders = {}

        # Pose
        gb, w = group("Telescope orientation", [
            ('pose_ha_deg',  'Hour angle (°)',   -180,180, self.p['pose_ha_deg'],  0, 1.0),
            ('pose_dec_deg', 'Declination (°)',   -180,180, self.p['pose_dec_deg'], 0, 1.0),
        ])
        self.sliders.update(w); scroll_layout.addWidget(gb)

        # Alt/Az readout
        self.alt_lbl = QLabel("Alt: --    Az: --")
        self.alt_lbl.setStyleSheet(
            "color:#ffdd88; font-size:12px; font-weight:bold;"
            "padding:4px 6px; background:#1a1400; border-radius:4px;")
        self.alt_lbl.setAlignment(Qt.AlignCenter)
        self.alt_lbl.setWordWrap(True)
        self.alt_lbl.setMaximumWidth(400)
        scroll_layout.addWidget(self.alt_lbl)

        # Site
        gb, w = group("Site", [
            ('lat_deg',        'Latitude (°)',        20,  70, self.p['lat_deg'],        1, 0.1),
            ('pier_h',         'Pier height (mm)',   400,1800, self.p['pier_h'],         0, 1.0),
            ('margin',         'Safety margin (mm)',   0, 500, self.p['margin'],         0, 1.0),
        ])
        self.sliders.update(w); scroll_layout.addWidget(gb)

        # Mount
        gb, w = group("Mount", [
            ('pa_len',         'Polar axis (mm)',     150, 500, self.p['pa_len'],         0, 1.0),
            ('dec_arm',        'DEC arm (mm)',         50, 600, self.p['dec_arm'],         0, 1.0),
            ('cw_shaft',       'CW shaft (mm)',       200, 800, self.p['cw_shaft'],        0, 1.0),
            ('cw_diam',        'CW diameter (mm)',     80, 350, self.p['cw_diam'],         0, 1.0),
            ('cw_pos',         'CW position (%)',      10,  95, self.p['cw_pos'],          0, 1.0),
            ('meridian_limit', 'CW-up max angle (°)',  0,  90, self.p['meridian_limit'],  0, 1.0),
        ])
        self.sliders.update(w); scroll_layout.addWidget(gb)

        # Telescope
        gb, w = group("Telescope dimensions", [
            ('tube_len',  'Tube length (mm)',   800,3000, self.p['tube_len'],  0, 1.0),
            ('tube_diam', 'Tube diameter (mm)', 100, 700, self.p['tube_diam'], 0, 1.0),
            ('balance',   'Balance from front', 100,1900, self.p['balance'],   0, 1.0),
        ])
        self.sliders.update(w); scroll_layout.addWidget(gb)

        # Envelope quality
        gb, w = group("Envelope quality", [
            ('ha_steps',  'HA samples',  12, 72, self.p['ha_steps'],  0, 1.0),
            ('dec_steps', 'Dec samples', 12, 48, self.p['dec_steps'], 0, 1.0),
        ])
        self.sliders.update(w); scroll_layout.addWidget(gb)

        # Wall positions
        gb, w = group("Wall positions (extra offset mm)", [
            ('wall_n', 'North wall',  0, 2000, self.p['wall_n'], 0, 1.0),
            ('wall_s', 'South wall',  0, 2000, self.p['wall_s'], 0, 1.0),
            ('wall_e', 'East wall',   0, 2000, self.p['wall_e'], 0, 1.0),
            ('wall_w', 'West wall',   0, 2000, self.p['wall_w'], 0, 1.0),
        ])
        self.sliders.update(w); scroll_layout.addWidget(gb)

        scroll_layout.addStretch()
        panel_layout.addWidget(scroll)

        # Compute button
        # Config load/save
        cfg_row = QHBoxLayout()
        BTN2 = ("QPushButton{{background:{bg};color:{fg};font-size:11px;"
                "font-weight:bold;padding:7px;border-radius:4px;border:none;}}"
                "QPushButton:hover{{background:{hov};}}")
        self.btn_load_cfg = QPushButton("⬆  Load config")
        self.btn_load_cfg.setStyleSheet(BTN2.format(bg='#223344',fg='white',hov='#2255aa'))
        self.btn_load_cfg.clicked.connect(self._load_config)
        self.btn_save_cfg = QPushButton("⬇  Save config")
        self.btn_save_cfg.setStyleSheet(BTN2.format(bg='#223322',fg='#aaccaa',hov='#335533'))
        self.btn_save_cfg.clicked.connect(self._save_config)
        cfg_row.addWidget(self.btn_load_cfg)
        cfg_row.addWidget(self.btn_save_cfg)
        panel_layout.addLayout(cfg_row)

        self.btn_compute = QPushButton("Compute envelope")
        self.btn_compute.setStyleSheet(
            "QPushButton{background:#224488;color:white;font-size:13px;"
            "font-weight:bold;padding:10px;border-radius:5px;border:none;}"
            "QPushButton:hover{background:#2255aa;}"
            "QPushButton:pressed{background:#113366;}"
            "QPushButton:disabled{background:#334;color:#666;}")
        self.btn_compute.clicked.connect(self._compute_envelope)
        panel_layout.addWidget(self.btn_compute)

        # Results
        self.result_lbl = QLabel("Envelope not yet computed.")
        self.result_lbl.setStyleSheet(
            "color:#aaffaa;font-size:12px;padding:6px;"
            "background:#0a1a0a;border-radius:4px;")
        self.result_lbl.setWordWrap(True)
        self.result_lbl.setFixedHeight(140)
        panel_layout.addWidget(self.result_lbl)

        root.addWidget(panel)

        # ── 3D view ────────────────────────────────────────────
        self.vtk_widget = QtInteractor(self)
        self.vtk_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        right_layout.addWidget(self.vtk_widget, stretch=1)

        # ── Horizon panel (below 3D view) ──────────────────────
        BTN = ("QPushButton{{background:{bg};color:{fg};font-size:11px;"
               "padding:5px;border-radius:3px;border:none;}}"
               "QPushButton:hover{{background:{hov};}}")
        hz_bottom = QWidget()
        hz_bottom.setFixedHeight(220)
        hz_bottom.setStyleSheet("background:#0e0e1e; border-top:1px solid #334;")
        hz_hbox = QHBoxLayout(hz_bottom)
        hz_hbox.setContentsMargins(8,4,8,4)
        hz_hbox.setSpacing(8)

        # Left: controls column
        hz_ctrl = QVBoxLayout()
        hz_ctrl.setSpacing(4)
        self.sl_altmin = LabelledSlider('Flat min alt (°)', 0, 45,
                                        self.p['alt_min'], 0, 1.0)
        self.sl_altmin.connect(self._on_altmin_change)
        hz_ctrl.addWidget(self.sl_altmin)
        btn_row = QVBoxLayout()
        self.btn_load_hz = QPushButton("Load…")
        self.btn_load_hz.setStyleSheet(BTN.format(bg='#223344',fg='white',hov='#2255aa'))
        self.btn_load_hz.clicked.connect(self._load_horizon)
        self.btn_save_hz = QPushButton("Save…")
        self.btn_save_hz.setStyleSheet(BTN.format(bg='#223322',fg='#aaccaa',hov='#335533'))
        self.btn_save_hz.clicked.connect(self._save_horizon)
        self.btn_clear_hz = QPushButton("Flat")
        self.btn_clear_hz.setStyleSheet(BTN.format(bg='#332222',fg='#ccaaaa',hov='#553333'))
        self.btn_clear_hz.clicked.connect(self._clear_horizon)
        btn_row.addWidget(self.btn_load_hz)
        btn_row.addWidget(self.btn_save_hz)
        btn_row.addWidget(self.btn_clear_hz)
        hz_ctrl.addLayout(btn_row)
        self.hz_file_lbl = QLabel("No file loaded — using flat horizon")
        self.hz_file_lbl.setStyleSheet("color:#888888; font-size:10px;")
        self.hz_file_lbl.setWordWrap(True)
        hz_ctrl.addWidget(self.hz_file_lbl)
        hz_ctrl.addStretch()
        hz_hbox.addLayout(hz_ctrl, stretch=0)

        # Right: interactive horizon canvas
        self.hz_canvas = HorizonCanvas()
        self.hz_canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.hz_canvas.horizon_changed.connect(self._on_horizon_edited)
        hz_hbox.addWidget(self.hz_canvas, stretch=1)

        right_layout.addWidget(hz_bottom, stretch=0)
        root.addWidget(right_widget, stretch=1)

        # Connect pose sliders for live update
        self.sliders['pose_ha_deg'].connect(self._on_pose_change)
        self.sliders['pose_dec_deg'].connect(self._on_pose_change)

        # Connect other sliders (param change only)
        for key, sl in self.sliders.items():
            if key not in ('pose_ha_deg','pose_dec_deg'):
                sl.connect(lambda val, k=key: self._on_param_change(k, val))

    # ── Scene setup ───────────────────────────────────────────
    def _setup_scene(self):
        pl = self.vtk_widget
        pl.set_background('#0a0a18')
        grid = pv.Plane(center=(0,0,0), direction=(0,0,1),
                        i_size=8000, j_size=8000,
                        i_resolution=32, j_resolution=32)
        pl.add_mesh(grid, color='#222244', opacity=0.5,
                    show_edges=True, edge_color='#333366', line_width=0.5)
        for txt,pt in [('N',[0,3200,5]),('S',[0,-3200,5]),
                       ('E',[3200,0,5]),('W',[-3200,0,5])]:
            pl.add_point_labels([np.array(pt,dtype=float)],[txt],
                                font_size=16,text_color='#556688',
                                bold=True,show_points=False)
        pl.show_axes()
        pl.camera.up = (0,0,1)
        pl.camera_position = [(5000,-7000,4000),(0,0,1200),(0,0,1)]
        try:
            from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTerrain
            pl.interactor.SetInteractorStyle(vtkInteractorStyleTerrain())
        except Exception:
            pass

    # ── Mount ─────────────────────────────────────────────────
    def _init_mount(self):
        pl = self.vtk_widget
        self.mount_meshes = []
        self.pose_actors  = []
        for mesh,color,opacity in build_mount_meshes(self.p):
            if mesh is None:
                self.mount_meshes.append(None)
                self.pose_actors.append(None)
                continue
            ug = mesh.extract_surface(algorithm='dataset_surface')
            a  = pl.add_mesh(ug,color=color,opacity=opacity,smooth_shading=True)
            self.mount_meshes.append(ug)
            self.pose_actors.append(a)

    def _draw_mount(self):
        for i,(mesh,color,opacity) in enumerate(build_mount_meshes(self.p)):
            old = self.mount_meshes[i]
            if old is None or mesh is None: continue
            new_surf = mesh.extract_surface(algorithm='dataset_surface')
            if new_surf.n_points == old.n_points:
                old.points[:] = new_surf.points
                old.Modified()
            else:
                a = self.pose_actors[i]
                if a:
                    try: self.vtk_widget.remove_actor(a)
                    except Exception: pass
                a = self.vtk_widget.add_mesh(new_surf,color=color,
                                             opacity=opacity,smooth_shading=True)
                self.mount_meshes[i] = new_surf
                self.pose_actors[i]  = a
        self.vtk_widget.render()

    # ── Envelope ──────────────────────────────────────────────
    def _draw_envelope(self):
        pl = self.vtk_widget
        for a in self.env_actors:
            try: pl.remove_actor(a)
            except Exception: pass
        self.env_actors.clear()

        cloud,box = self.cloud,self.box
        if len(cloud)>0:
            a = pl.add_mesh(pv.PolyData(cloud.astype(np.float32)),
                            color='#4499ff',point_size=3,
                            render_points_as_spheres=True,opacity=0.15)
            self.env_actors.append(a)
            shadow=cloud.copy().astype(np.float32); shadow[:,2]=2.
            a = pl.add_mesh(pv.PolyData(shadow),color='#44ccff',
                            point_size=3,render_points_as_spheres=True,opacity=0.40)
            self.env_actors.append(a)
        if box:
            a = pl.add_mesh(shed_wireframe(box),color='#44ee66',line_width=2)
            self.env_actors.append(a)
            fp=np.array([[box['ex'],box['ny'],3],[box['wx'],box['ny'],3],
                         [box['wx'],box['sy'],3],[box['ex'],box['sy'],3]],float)
            fl=pv.PolyData(); fl.points=fp
            fl.lines=np.array([2,0,1,2,1,2,2,2,3,2,3,0])
            a=pl.add_mesh(fl,color='#aaffaa',line_width=3)
            self.env_actors.append(a)
            cx=(box['ex']+box['wx'])/2.; cy=(box['ny']+box['sy'])/2.
            for pt,txt in [
                ([cx,box['sy']-400,5],   "E-W: {:.2f}m".format(box['ew']/1000)),
                ([box['ex']+400,cy,5],   "N-S: {:.2f}m".format(box['ns']/1000)),
                ([box['ex']+400,box['ny'],box['hz']/2], "H: {:.2f}m".format(box['h']/1000)),
            ]:
                a=pl.add_point_labels([np.array(pt,dtype=float)],[txt],
                                      font_size=13,text_color='#aaffaa',
                                      bold=True,show_points=False)
                self.env_actors.append(a)

            # Pier-to-wall arrows at floor level (Z=10)
            zh = 10.
            pier = np.array([0., 0., zh])
            arrow_color = '#ffdd44'
            for wall_pt, label_offset, dist, txt in [
                (np.array([0.,        box['ny'], zh]), np.array([200., 0., 0.]),
                 box['ny'],  "→N {:.0f}mm".format(box['ny'])),
                (np.array([0.,        box['sy'], zh]), np.array([200., 0., 0.]),
                 -box['sy'], "→S {:.0f}mm".format(-box['sy'])),
                (np.array([box['ex'], 0.,        zh]), np.array([0., 200., 0.]),
                 box['ex'],  "→E {:.0f}mm".format(box['ex'])),
                (np.array([box['wx'], 0.,        zh]), np.array([0., 200., 0.]),
                 -box['wx'], "→W {:.0f}mm".format(-box['wx'])),
            ]:
                direction = wall_pt - pier
                length    = np.linalg.norm(direction)
                if length < 1.: continue
                arrow = pv.Arrow(start=pier, direction=direction,
                                 tip_length=0.08, tip_radius=0.03,
                                 shaft_radius=0.01, scale=length)
                a = pl.add_mesh(arrow, color=arrow_color)
                self.env_actors.append(a)
                mid = (pier + wall_pt) / 2. + label_offset
                a = pl.add_point_labels([mid], [txt],
                                        font_size=12, text_color=arrow_color,
                                        bold=True, show_points=False)
                self.env_actors.append(a)
            asym=abs(box['eMax']-box['wMax'])
            surface = box['ew'] * box['ns'] / 1e6   # m²
            txt=("E-W width:    {:.2f} m\n"
                 "N-S depth:    {:.2f} m\n"
                 "Surface:      {:.2f} m²\n"
                 "Clear height: {:.2f} m\n"
                 "E reach: {:.0f}mm   W reach: {:.0f}mm\n"
                 "Pier→N: {:.0f}mm   Pier→S: {:.0f}mm\n"
                 "Pier→E: {:.0f}mm   Pier→W: {:.0f}mm").format(
                box['ew']/1000, box['ns']/1000, surface, box['h']/1000,
                box['eMax'], box['wMax'],
                box['ny'], -box['sy'],
                box['ex'], -box['wx'])
            if asym>80:
                txt+="\n⚠ E/W asymmetry: {:.0f}mm — pier off-centre".format(asym)
            self.result_lbl.setText(txt)
        pl.render()

    # ── Horizon ───────────────────────────────────────────────
    def _load_horizon(self):
        path,_ = QFileDialog.getOpenFileName(
            self, "Load horizon file", "",
            "Text files (*.txt *.hor *.csv);;All files (*)")
        if not path: return
        try:
            self.horizon.load_file(path)
            name = os.path.basename(path)
            self.hz_file_lbl.setText("Loaded: " + name + " (drag to edit)")
            self.hz_file_lbl.setStyleSheet("color:#88ff88; font-size:10px;")
            self._update_horizon_plot()
        except Exception as e:
            QMessageBox.warning(self, "Horizon file error", str(e))

    def _save_horizon(self):
        path,_ = QFileDialog.getSaveFileName(
            self, "Save horizon file", "",
            "Text files (*.txt *.hor);;All files (*)")
        if not path: return
        try:
            az, alt = self.horizon.get_points()
            with open(path, 'w') as f:
                f.write("# Horizon profile — az_deg  alt_deg\n")
                for a, h in zip(az, alt):
                    f.write("{:.1f}  {:.1f}\n".format(a, h))
            self.hz_file_lbl.setText("Saved: " + os.path.basename(path))
        except Exception as e:
            QMessageBox.warning(self, "Save error", str(e))

    def _clear_horizon(self):
        alt = float(self.sl_altmin.value())
        self.horizon.set_flat(alt)
        self.hz_file_lbl.setText("No file loaded — using flat horizon")
        self.hz_file_lbl.setStyleSheet("color:#888888; font-size:10px;")
        self._update_horizon_plot()

    def _update_horizon_plot(self):
        self.hz_canvas.update_profile(self.horizon, float(self.sl_altmin.value()))
        # Ensure canvas has reference to our horizon object for editing
        self.hz_canvas.horizon = self.horizon

    def _on_horizon_edited(self, horizon):
        # Called when user drags the horizon chart
        # Horizon object is already updated; just refresh the alt label
        self._update_alt_label()

    def _on_altmin_change(self, val):
        self.p['alt_min'] = val
        if self.horizon.is_flat():
            self.horizon.set_flat(val)
            self._update_horizon_plot()

    # ── Callbacks ─────────────────────────────────────────────
    def _update_alt_label(self):
        ha  = float(self.p['pose_ha_deg'])
        dec = float(self.p['pose_dec_deg'])
        lat = float(self.p['lat_deg'])
        alt = compute_altitude(ha, dec, lat)
        az  = compute_azimuth(ha, dec, lat)
        min_alt = float(self.horizon.min_alt(az))
        below = alt < min_alt
        color = "#ff6666" if below else "#ffdd88"
        warn  = "  ⚠ below horizon" if below else ""
        self.alt_lbl.setStyleSheet(
            "color:"+color+";font-size:12px;font-weight:bold;"
            "padding:4px 6px;background:#1a1400;border-radius:4px;")
        ha_deg = float(self.p['pose_ha_deg'])
        ha_deg = ((ha_deg + 180.) % 360.) - 180.  # normalise to -180..+180
        ml     = float(self.p.get('meridian_limit', 45))
        # Forbidden zone: -(180-ml) <= HA <= -ml
        lo = -(180.0 - ml)   # e.g. -135 for ml=45
        hi = -ml             # e.g.  -45 for ml=45
        cw_str = ""
        if lo <= ha_deg <= hi:
            # Inside forbidden zone
            cw_str = "  ⚠ CW-up forbidden!"
            color  = "#ff6666"
        elif -ml < ha_deg < 0:
            # Approaching forbidden zone from safe side (between 0 and -ml)
            cw_str = "  CW approaching ({:.0f}°, limit {:.0f}°)".format(ha_deg, -ml)
        self.alt_lbl.setStyleSheet(
            "color:"+color+";font-size:11px;font-weight:bold;"
            "padding:4px 6px;background:#1a1400;border-radius:4px;")
        self.alt_lbl.setText(
            "Alt:{:+.1f}°  Az:{:.1f}°  Hz:{:.1f}°{}{}".format(
                alt, az, min_alt, warn, cw_str))

    def _on_pose_change(self, val):
        self.p['pose_ha_deg']  =  self.sliders['pose_ha_deg'].value()
        self.p['pose_dec_deg'] =  self.sliders['pose_dec_deg'].value()
        self._update_alt_label()
        self._draw_mount()

    def _on_param_change(self, key, val):
        self.p[key] = val

    def _compute_envelope(self):
        if self.worker and self.worker.isRunning(): return
        for key,sl in self.sliders.items():
            self.p[key] = sl.value()
        self.p['alt_min'] = self.sl_altmin.value()
        self.btn_compute.setEnabled(False)
        self.btn_compute.setText("Computing…")
        self.result_lbl.setText("Computing envelope, please wait…")
        self.worker = EnvelopeWorker(self.p, self.horizon)
        self.worker.finished.connect(self._on_envelope_done)
        self.worker.start()

    def _on_envelope_done(self, cloud, box):
        self.cloud = cloud; self.box = box
        self._draw_envelope()
        self._draw_mount()
        self.btn_compute.setEnabled(True)
        self.btn_compute.setText("Compute envelope")

    def _load_config(self):
        import json
        path, _ = QFileDialog.getOpenFileName(
            self, "Load configuration", "",
            "JSON files (*.json);;All files (*)")
        if not path: return
        try:
            with open(path, 'r') as f:
                cfg = json.load(f)
            # Update params and sliders
            for key, val in cfg.items():
                if key == 'alt_min':
                    self.p[key] = val
                    self.sl_altmin.slider.setValue(int(val))
                elif key in self.sliders:
                    self.p[key] = val
                    sl = self.sliders[key]
                    sl.slider.setValue(int(val / sl.scale))
                else:
                    self.p[key] = val
            self._update_alt_label()
            self._draw_mount()
            QMessageBox.information(self, "Config loaded",
                                    "Configuration loaded from:\n" + path)
        except Exception as e:
            QMessageBox.warning(self, "Load error", str(e))

    def _save_config(self):
        import json
        # Collect current values from all sliders
        for key, sl in self.sliders.items():
            self.p[key] = sl.value()
        self.p['alt_min'] = self.sl_altmin.value()
        path, _ = QFileDialog.getSaveFileName(
            self, "Save configuration", "",
            "JSON files (*.json);;All files (*)")
        if not path: return
        if not path.endswith('.json'):
            path += '.json'
        try:
            # Exclude internal/display-only keys
            save_keys = [k for k in self.p if not k.startswith('_')]
            cfg = {k: self.p[k] for k in save_keys}
            with open(path, 'w') as f:
                json.dump(cfg, f, indent=2)
            QMessageBox.information(self, "Config saved",
                                    "Configuration saved to:\n" + path)
        except Exception as e:
            QMessageBox.warning(self, "Save error", str(e))

    def _show_manual(self):
        from PyQt5.QtWidgets import QDialog, QVBoxLayout, QTextBrowser, QPushButton
        dlg = QDialog(self)
        dlg.setWindowTitle("AstroShed — User Manual")
        dlg.resize(680, 620)
        dlg.setStyleSheet("background:#12121e; color:#ccccee;")
        layout = QVBoxLayout(dlg)
        tb = QTextBrowser()
        tb.setStyleSheet(
            "background:#1a1a2a; color:#ccccee; font-size:12px;"
            "border:1px solid #334; border-radius:4px;")
        tb.setOpenExternalLinks(True)
        tb.setHtml("""
<style>
  body  { font-family: sans-serif; font-size: 12px; color: #ccccee; margin: 10px; }
  h1    { color: #88aaff; font-size: 16px; border-bottom: 1px solid #334; padding-bottom: 4px; }
  h2    { color: #aaccff; font-size: 13px; margin-top: 14px; }
  b     { color: #ffffff; }
  code  { background: #0a0a18; padding: 1px 4px; border-radius: 3px; }
  table { border-collapse: collapse; width: 100%; margin-top: 6px; }
  td, th { padding: 4px 8px; border: 1px solid #334; vertical-align: top; }
  th    { background: #16162a; color: #aaaacc; }
  tr:nth-child(even) { background: #14141e; }
</style>

<h1>AstroShed — Minimum Size Estimator</h1>
<p>This tool computes the minimum dimensions of an observatory shed (or roll-off roof)
needed to house a German Equatorial Mount (GEM) telescope, taking into account the full
range of valid pointing positions, the local horizon profile, and the meridian flip limit.</p>

<h2>Telescope orientation</h2>
<table>
  <tr><th>Parameter</th><th>Description</th></tr>
  <tr><td><b>Hour angle (°)</b></td><td>Current HA of the telescope, −180 to +180°.
      0 = meridian (south), +90 = west, −90 = east.</td></tr>
  <tr><td><b>Declination (°)</b></td><td>Current Dec of the telescope, −180 to +180°
      (full range to cover both normal and meridian-flipped orientations).</td></tr>
</table>
<p>The status bar below these sliders shows the current Altitude, Azimuth, horizon limit
at that azimuth, and any CW-up warning.</p>

<h2>Site</h2>
<table>
  <tr><th>Parameter</th><th>Description</th></tr>
  <tr><td><b>Latitude (°)</b></td><td>Observer latitude. Affects polar axis tilt and
      the sky coverage calculation.</td></tr>
  <tr><td><b>Pier height (mm)</b></td><td>Height of the top of the pier above the floor.
      Directly sets the mount junction height.</td></tr>
  <tr><td><b>Safety margin (mm)</b></td><td>Extra clearance added to all four walls and
      used as a buffer around the point cloud envelope.</td></tr>
</table>

<h2>Horizon profile</h2>
<p>Defines the minimum observable altitude at each azimuth. Poses below the horizon
are excluded from the envelope calculation.</p>
<table>
  <tr><th>Control</th><th>Description</th></tr>
  <tr><td><b>Flat min altitude (°)</b></td><td>Used when no horizon file is loaded.
      Sets a uniform minimum altitude in all directions.</td></tr>
  <tr><td><b>Load…</b></td><td>Load a horizon file (text, one <code>az alt</code>
      pair per line, azimuth 0=N 90=E 180=S 270=W).</td></tr>
  <tr><td><b>Save…</b></td><td>Save the current horizon profile to a file.</td></tr>
  <tr><td><b>Flat</b></td><td>Reset to a flat horizon at the current slider value.</td></tr>
  <tr><td><b>Chart</b></td><td>Click and drag directly on the chart to sculpt the
      horizon profile interactively.</td></tr>
</table>

<h2>Mount</h2>
<table>
  <tr><th>Parameter</th><th>Description</th></tr>
  <tr><td><b>Polar axis (mm)</b></td><td>Length of the polar (RA) axis arm from the
      pier top to the DEC axis junction.</td></tr>
  <tr><td><b>DEC arm (mm)</b></td><td>Length of the DEC axis arm from the junction
      to the tube saddle centre.</td></tr>
  <tr><td><b>CW shaft (mm)</b></td><td>Length of the counterweight shaft.</td></tr>
  <tr><td><b>CW diameter (mm)</b></td><td>Diameter of the counterweight disc.</td></tr>
  <tr><td><b>CW position (%)</b></td><td>Position of the counterweight along the shaft
      as a percentage (0 = at junction, 100 = at shaft tip).</td></tr>
  <tr><td><b>CW-up max angle (°)</b></td><td>Maximum allowed angle past horizontal for
      the counterweight shaft. Defines the meridian flip forbidden zone:
      HA between −(180°−limit) and −limit is excluded.</td></tr>
</table>

<h2>Telescope dimensions</h2>
<table>
  <tr><th>Parameter</th><th>Description</th></tr>
  <tr><td><b>Tube length (mm)</b></td><td>Total length of the optical tube.</td></tr>
  <tr><td><b>Tube diameter (mm)</b></td><td>Outer diameter of the tube.</td></tr>
  <tr><td><b>Balance from front (mm)</b></td><td>Distance from the front (sky-end) of
      the tube to the balance point on the DEC saddle.</td></tr>
</table>

<h2>Envelope quality</h2>
<table>
  <tr><th>Parameter</th><th>Description</th></tr>
  <tr><td><b>HA samples</b></td><td>Number of hour angle steps in the sweep (12–72).
      Higher = more accurate envelope but slower computation.</td></tr>
  <tr><td><b>Dec samples</b></td><td>Number of declination steps (12–48).</td></tr>
</table>

<h2>Wall positions</h2>
<p>Extra offset (mm) added to each wall beyond the computed envelope + safety margin.
Useful to model a real building where one wall may be further away than the minimum.
The wall height is then recalculated for the actual wall position.</p>

<h2>Wall height calculation</h2>
<p>For each valid telescope pose, the tube is extended to 20 m along its optical axis.
The intersection of this extended cylinder with each wall plane forms an ellipse.
The <b>minimum Z</b> of all ellipse intersection points across all poses gives the
required wall height — the lowest point through which the sky must remain visible.</p>

<h2>Configuration</h2>
<p><b>⬆ Load config</b> / <b>⬇ Save config</b> — save and restore all parameters
(except the horizon profile) as a JSON file.</p>

<h2>3D view navigation</h2>
<table>
  <tr><td><b>Left drag</b></td><td>Rotate</td></tr>
  <tr><td><b>Right drag / scroll</b></td><td>Zoom</td></tr>
  <tr><td><b>Middle drag</b></td><td>Pan</td></tr>
</table>
        """)
        layout.addWidget(tb)
        close_btn = QPushButton("Close")
        close_btn.setStyleSheet(
            "QPushButton{background:#224488;color:white;font-size:12px;"
            "padding:6px;border-radius:4px;border:none;}"
            "QPushButton:hover{background:#2255aa;}")
        close_btn.clicked.connect(dlg.accept)
        layout.addWidget(close_btn)
        dlg.exec_()

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            self.worker.quit(); self.worker.wait()
        self.vtk_widget.close()
        event.accept()

# ─────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────
def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    pal = QPalette()
    pal.setColor(QPalette.Window,          QColor(20,20,35))
    pal.setColor(QPalette.WindowText,      QColor(200,200,220))
    pal.setColor(QPalette.Base,            QColor(15,15,25))
    pal.setColor(QPalette.AlternateBase,   QColor(25,25,40))
    pal.setColor(QPalette.Text,            QColor(200,200,220))
    pal.setColor(QPalette.Button,          QColor(30,30,50))
    pal.setColor(QPalette.ButtonText,      QColor(200,200,220))
    pal.setColor(QPalette.Highlight,       QColor(40,80,160))
    pal.setColor(QPalette.HighlightedText, QColor(255,255,255))
    app.setPalette(pal)
    win = GEMWindow()
    win.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()
