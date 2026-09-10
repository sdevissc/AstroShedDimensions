"""
AstroShed — Minimum Size Estimator
Computes the minimum observatory shed dimensions for one or more
GEM telescopes sharing the same shed.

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

Multi-telescope model:
    Each telescope has its own mount/tube dimensions, its own current
    pose (for the 3D preview), and its own pier position, given in the
    shed's own (u,v) frame — i.e. relative to the shed, not to true
    compass directions. That position is rotated into true-compass
    world coordinates using the shed's wall-angle before any geometry
    or sweep is computed, so telescopes stay put relative to the shed
    walls even if you change the shed's compass orientation.
    Latitude, horizon profile, safety margin and sweep resolution are
    shared site-wide (one real sky, one real site) and live in the
    "shed" parameter set rather than per telescope.
    Collision between telescopes is not computed numerically — each
    telescope's swept envelope and current pose are drawn in a distinct
    colour in the 3D view so overlaps are easy to spot visually, which
    is far easier to interpret than raw point-to-point distances.
"""

import sys
import os
import numpy as np

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGroupBox, QLabel, QSlider, QPushButton, QSizePolicy,
    QScrollArea, QFrame, QFileDialog, QMessageBox, QCheckBox,
    QRadioButton, QButtonGroup, QTabWidget, QSpinBox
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
# Shed-level: shared by the whole site / building, not per telescope.
SHED_DEFAULTS = dict(
    lat_deg        = 46.2,
    alt_min        = 20,
    margin         = 200,
    ha_steps       = 48,
    dec_steps      = 32,
    wall_n         = 0,
    wall_s         = 0,
    wall_e         = 0,
    wall_w         = 0,
    wall_angle_deg = 0,
)

# Per-telescope: each telescope instance gets its own copy of these.
# pier_u / pier_v are the pier position in the shed's own (u,v) frame
# (millimetres), NOT true compass coordinates.
TELESCOPE_DEFAULTS = dict(
    pier_u         = 0,
    pier_v         = 0,
    pier_h         = 1000,
    meridian_limit = 45,
    pa_len         = 280,
    ra_axis_diam   = 96,    # polar/RA axis rod diameter (pier-to-junction arm)
    dec_arm        = 350,
    dec_axis_diam  = 56,    # DEC axis rod diameter (junction-to-tube and
                            # junction-to-counterweight arms share this rod)
    cw_shaft       = 495,
    cw_diam        = 250,
    cw_pos         = 65,
    tube_len       = 2000,
    tube_diam      = 560,
    balance        = 1333,
    pose_ha_deg    = -30,
    pose_dec_deg   = 46,
)

# Distinct colours cycled across telescopes, used for both the swept
# envelope point cloud and the tube/counterweight in the 3D view, so
# two telescopes' geometry is easy to tell apart (and spot overlaps in).
TELESCOPE_COLORS = [
    '#44aaee', '#ee6644', '#66ee88', '#dd66ee',
    '#eecc44', '#66ddee', '#ee4488', '#aaee44',
]

# ─────────────────────────────────────────────────────────────────
# Horizon profile
# ─────────────────────────────────────────────────────────────────
class HorizonProfile:
    """
    Piecewise-linear horizon: alt_min as function of azimuth.
    Azimuth: 0=N, 90=E, 180=S, 270=W (degrees).
    Falls back to a flat horizon at alt_min if no file is loaded.
    Shared site-wide across all telescopes.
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

def to_local_xy(x, y, wall_angle_deg):
    """Rotate world (East,North) coords into the shed's wall-aligned (u,v)
    frame, where the shed rectangle is rotated wall_angle_deg clockwise
    (compass sense) from true North/East. Vectorized over arrays or scalars."""
    a = np.radians(wall_angle_deg)
    c, s = np.cos(a), np.sin(a)
    u =  x*c + y*s
    v = -x*s + y*c
    return u, v

def to_world_xy(u, v, wall_angle_deg):
    """Inverse of to_local_xy: shed-local (u,v) -> world (East,North)."""
    a = np.radians(wall_angle_deg)
    c, s = np.cos(a), np.sin(a)
    x = u*c - v*s
    y = u*s + v*c
    return x, y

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

def junction_w(lat, pa, mh, pier_xy=(0.,0.)):
    """pier_xy: (x_east, y_north) world position of the pier's base,
    already converted from the shed-local (u,v) frame by the caller."""
    p = norm([0., np.cos(lat), np.sin(lat)])
    return np.array([float(pier_xy[0]), float(pier_xy[1]), float(mh)]) + p*pa

def tube_center_w(lat, pa, da, ha, dec, mh, td, pier_xy=(0.,0.)):
    _, dAxis,_,_ = get_frame(lat, ha, dec)
    J = junction_w(lat, pa, mh, pier_xy)
    return J + dAxis*da + dAxis*(td/2.)

def tube_pt_w(tx, ry, rz, lat, pa, da, ha, dec, mh, td, pier_xy=(0.,0.)):
    _, dAxis, tAxis, rAxis = get_frame(lat, ha, dec)
    C = tube_center_w(lat, pa, da, ha, dec, mh, td, pier_xy)
    return C + tAxis*tx + dAxis*ry + rAxis*rz

def dec_pt_w(offset, lat, pa, ha, mh, pier_xy=(0.,0.)):
    _, dAxis,_,_ = get_frame(lat, ha, 0.)
    return junction_w(lat, pa, mh, pier_xy) + dAxis*offset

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
    sin_az = -np.sin(ha)*np.cos(dec)*np.cos(lat)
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

def build_mount_meshes(p, pier_xy=(0.,0.), color=None):
    """p must contain the telescope's own params plus 'lat_deg' (merged
    in from the shed parameters by the caller). pier_xy is the pier's
    world (East,North) position. color, if given, tints the tube and
    counterweight so this telescope is visually distinguishable."""
    lat = np.radians(float(p['lat_deg']))
    mh  = float(p['pier_h']);  pa = float(p['pa_len']); da = float(p['dec_arm'])
    sl  = float(p['cw_shaft']); cd = float(p['cw_diam']); cp = float(p['cw_pos'])/100.
    tl  = float(p['tube_len']); td = float(p['tube_diam']); bal = float(p['balance'])
    ra_r  = float(p.get('ra_axis_diam', 96.))/2.
    dec_r = float(p.get('dec_axis_diam', 56.))/2.
    ha  = np.radians(float(p['pose_ha_deg']))
    dec = np.radians(float(p['pose_dec_deg']))
    px, py = float(pier_xy[0]), float(pier_xy[1])

    J   = junction_w(lat, pa, mh, pier_xy)
    _,dA,tA,_  = get_frame(lat, ha, dec)
    _,dA0,_,_  = get_frame(lat, ha, 0.)
    dec_tip = J + dA*da
    C       = dec_tip + dA*(td/2.)
    tF = C + tA*bal;  tR = C - tA*(tl-bal)
    cP = dec_pt_w(-sl, lat, pa, ha, mh, pier_xy)
    cwC= dec_pt_w(-sl*cp, lat, pa, ha, mh, pier_xy)

    tube_color = color if color else '#44aaee'
    cw_color   = color if color else '#ddbb33'

    return [
        (make_cylinder([px,py,0],[px,py,mh], 55,20), '#888888', 1.0),
        (make_cylinder([px,py,mh], J,        ra_r,16), '#dd7722', 1.0),
        (make_cylinder(J, dec_tip,       dec_r,14), '#4488dd', 1.0),
        (make_cylinder(J, cP,            dec_r,14), '#4488dd', 1.0),
        (make_cylinder(tR, tF,  td/2.,   32),    tube_color, 0.82),
        (pv.Cylinder(center=cwC, direction=-dA0,
                     radius=cd/2., height=cd*0.32,
                     resolution=24, capping=True),  cw_color, 1.0),
    ]

def build_envelope(p, horizon, pier_xy=(0.,0.)):
    """Sweeps HA x Dec for ONE telescope and returns its point cloud and
    pose list, in true-compass world coordinates. p must contain the
    telescope's own params plus 'lat_deg', 'ha_steps', 'dec_steps'
    (merged in from the shed parameters by the caller)."""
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

    cloud   = []
    poses   = []       # (C, tAxis, rAxis, r) per valid pose for wall computation

    for ha in ha_all:
        for dec in dec_all:
            if not alt_ok(ha, dec, lat, horizon):
                continue
            if not cw_up_ok(ha, float(p.get('meridian_limit', 45))):
                continue
            _, dAxis, tAxis, rAxis = get_frame(lat, ha, dec)
            J = junction_w(lat, pa, mh, pier_xy)
            C = J + dAxis*da + dAxis*(td/2.)
            for tx, ry, rz in spts:
                w = C + tAxis*tx + dAxis*ry + rAxis*rz
                if np.all(np.isfinite(w)):
                    cloud.append(w)
            poses.append((C, tAxis, rAxis, td/2.))

    cloud_arr = np.array(cloud, dtype=float) if cloud else np.zeros((0,3))
    return cloud_arr, poses

def compute_shed(cloud, margin, poses=None, wall_offsets=None, wall_angle_deg=0.0):
    """
    cloud/poses may be the concatenation of several telescopes' envelopes,
    so the returned box is the minimum shed that fits ALL of them.

    wall_angle_deg: orientation of the shed's rectangular footprint relative
    to true North/East (compass, clockwise-positive). 0 = walls run exactly
    N-S/E-W as before. The mount geometry itself (built in true-compass
    world coordinates by build_envelope) is unaffected — only the shed
    footprint/walls are rotated relative to it, since a real polar axis
    must keep pointing at the true pole regardless of how the shed is built.
    """
    if len(cloud)==0: return None
    m   = float(margin)
    ang = float(wall_angle_deg)

    # Project the point cloud into the wall-aligned (u,v) frame
    u, v = to_local_xy(cloud[:,0], cloud[:,1], ang)
    eu = u.max(); wu = u.min()
    nv = v.max(); sv = v.min()

    # Apply per-wall offsets (positive = move wall outward from pier centre)
    wo = wall_offsets or {}
    eu_w = eu + m + float(wo.get('wall_e', 0))
    wu_w = wu - m - float(wo.get('wall_w', 0))
    nv_w = nv + m + float(wo.get('wall_n', 0))
    sv_w = sv - m - float(wo.get('wall_s', 0))

    # Wall height: extend each pose tube to 20 m, intersect with wall planes,
    # record the minimum Z of each ellipse intersection.
    # Wall height = minimum across all poses (most constraining intersection).
    # While scanning, also track the exact 3D point that produces this
    # minimum, so the UI can mark it (e.g. with a red dot) for the user.
    N_ELL = 72
    phi     = np.linspace(0, 2*np.pi, N_ELL, endpoint=False)
    cos_phi = np.cos(phi); sin_phi = np.sin(phi)
    walls   = [('E', 0, eu_w), ('W', 0, wu_w), ('N', 1, nv_w), ('S', 1, sv_w)]

    wall_h        = None
    crit_point_uv = None   # (u, v) of the limiting point, wall-local frame
    crit_wall     = None   # 'N'/'S'/'E'/'W'
    if poses:
        for C, tAxis, rAxis, r in poses:
            dAxis2 = np.cross(tAxis, rAxis)
            # Rotate the pose's center and axes into the wall-local (u,v,z) frame
            Cu,  Cv  = to_local_xy(C[0],      C[1],      ang)
            tu,  tv  = to_local_xy(tAxis[0],  tAxis[1],  ang)
            ru,  rv  = to_local_xy(rAxis[0],  rAxis[1],  ang)
            du,  dv  = to_local_xy(dAxis2[0], dAxis2[1], ang)
            C_l = (Cu, Cv, C[2])
            t_l = (tu, tv, tAxis[2])
            r_l = (ru, rv, rAxis[2])
            d_l = (du, dv, dAxis2[2])
            for wname, axis, wall_val in walls:
                ta = t_l[axis]
                if abs(ta) < 1e-9:
                    continue
                rim    = r * (r_l[axis]*cos_phi + d_l[axis]*sin_phi)
                t_vals = (wall_val - C_l[axis] - rim) / ta
                valid  = t_vals > 0
                if not valid.any():
                    continue
                z_vals = C_l[2] + t_l[2]*t_vals + r*(r_l[2]*cos_phi + d_l[2]*sin_phi)
                z_masked = np.where(valid, z_vals, np.inf)
                k = int(np.argmin(z_masked))
                z_min = z_masked[k]
                if not np.isfinite(z_min) or z_min <= 0:
                    continue
                if wall_h is None or z_min < wall_h:
                    wall_h = z_min
                    other_axis = 1 - axis
                    other_val = (C_l[other_axis] + t_l[other_axis]*t_vals[k]
                                 + r*(r_l[other_axis]*cos_phi[k] + d_l[other_axis]*sin_phi[k]))
                    crit_point_uv = (wall_val, other_val) if axis == 0 else (other_val, wall_val)
                    crit_wall = wname

    crit_point_world = None
    if crit_point_uv is not None:
        cx, cy = to_world_xy(crit_point_uv[0], crit_point_uv[1], ang)
        crit_point_world = (cx, cy, wall_h)

    if wall_h is None:
        tol = m + 50
        near_ew = (u >= eu-tol) | (u <= wu+tol)
        near_ns = (v >= nv-tol) | (v <= sv+tol)
        wall_pts = cloud[near_ew | near_ns]
        wall_h = wall_pts[:,2].max() if len(wall_pts) > 0 else cloud[:,2].max()

    return dict(
        ex=eu_w, wx=wu_w, ny=nv_w, sy=sv_w,
        hz=wall_h,
        ew=eu_w-wu_w, ns=nv_w-sv_w,
        h=wall_h,
        eMax=eu, wMax=-wu,
        wall_angle_deg=ang,
        crit_point=crit_point_world,   # (x,y,z) world coords of the point that
                                        # sets the wall height, or None if the
                                        # fallback (no-poses) path was used
        crit_wall=crit_wall,           # 'N'/'S'/'E'/'W', or None
        sizing_mode='footprint_first',
    )

def height_crossing_points(poses, height):
    """For a fixed target wall height, find where each valid pose's
    extended sightline is exactly at that height (sampled around the
    tube's circular cross-section), for every pose whose ray actually
    reaches that height while still moving outward (t>0). Returns an
    (N,2) array of world (x,y) points — the horizontal position each
    such sightline would be at when it passes through the given height,
    i.e. where a wall built to exactly this height must not intrude."""
    if not poses:
        return np.zeros((0, 2))
    N_ELL = 72
    phi     = np.linspace(0, 2*np.pi, N_ELL, endpoint=False)
    cos_phi = np.cos(phi); sin_phi = np.sin(phi)
    pts = []
    for C, tAxis, rAxis, r in poses:
        dAxis2 = np.cross(tAxis, rAxis)
        tz = tAxis[2]
        if abs(tz) < 1e-9:
            continue
        rim_z  = r * (rAxis[2]*cos_phi + dAxis2[2]*sin_phi)
        t_vals = (height - C[2] - rim_z) / tz
        valid  = t_vals > 0
        if not valid.any():
            continue
        rim_x = r * (rAxis[0]*cos_phi + dAxis2[0]*sin_phi)
        rim_y = r * (rAxis[1]*cos_phi + dAxis2[1]*sin_phi)
        x = C[0] + tAxis[0]*t_vals + rim_x
        y = C[1] + tAxis[1]*t_vals + rim_y
        pts.append(np.stack([x[valid], y[valid]], axis=1))
    if not pts:
        return np.zeros((0, 2))
    return np.concatenate(pts, axis=0)

def compute_shed_from_height(cloud, margin, poses, wall_offsets, wall_angle_deg, fixed_height):
    """Alternate sizing mode: the wall height is a fixed, user-chosen value
    (e.g. enough for the mount's parking position) rather than computed.
    Wall POSITIONS are derived instead, so that at exactly this height,
    no valid pose's sightline is obstructed. Each wall is still never
    allowed closer than the plain mechanical-clearance footprint (margin
    around the swept point cloud) — sky clearance can only push a wall
    FARTHER out, never let it come in closer than physical safety allows.
    """
    if len(cloud) == 0:
        return None
    m   = float(margin)
    ang = float(wall_angle_deg)
    h   = float(fixed_height)

    # Physical clearance floor (same basis as compute_shed's normal footprint)
    u_phys, v_phys = to_local_xy(cloud[:,0], cloud[:,1], ang)
    eu_phys, wu_phys = u_phys.max(), u_phys.min()
    nv_phys, sv_phys = v_phys.max(), v_phys.min()

    # Sky-clearance requirement at the fixed height
    hpts = height_crossing_points(poses, h)
    if len(hpts):
        u_sky, v_sky = to_local_xy(hpts[:,0], hpts[:,1], ang)
        eu_sky, wu_sky = u_sky.max(), u_sky.min()
        nv_sky, sv_sky = v_sky.max(), v_sky.min()
    else:
        eu_sky, wu_sky, nv_sky, sv_sky = eu_phys, wu_phys, nv_phys, sv_phys

    eu = max(eu_phys, eu_sky); wu = min(wu_phys, wu_sky)
    nv = max(nv_phys, nv_sky); sv = min(sv_phys, sv_sky)

    wo = wall_offsets or {}
    # Margin applies to the mechanical-clearance requirement; the
    # sky-clearance value is already the exact position a wall must reach
    # to graze the limiting sightline, so it isn't margined a second time.
    eu_w = max(eu_phys + m + float(wo.get('wall_e', 0)), eu_sky)
    wu_w = min(wu_phys - m - float(wo.get('wall_w', 0)), wu_sky)
    nv_w = max(nv_phys + m + float(wo.get('wall_n', 0)), nv_sky)
    sv_w = min(sv_phys - m - float(wo.get('wall_s', 0)), sv_sky)

    # Diagnostic marker: which wall (if any) got pushed out by the sky
    # constraint beyond the margined mechanical-clearance requirement.
    directions = [('E', eu_sky, eu_phys + m + float(wo.get('wall_e', 0)), 1),
                  ('W', wu_sky, wu_phys - m - float(wo.get('wall_w', 0)), -1),
                  ('N', nv_sky, nv_phys + m + float(wo.get('wall_n', 0)), 1),
                  ('S', sv_sky, sv_phys - m - float(wo.get('wall_s', 0)), -1)]
    best_dir, best_margin = None, 0.0
    for name, sky_val, phys_margined_val, sign in directions:
        pushed_by = sign * (sky_val - phys_margined_val)
        if pushed_by > best_margin:
            best_margin, best_dir = pushed_by, name

    crit_point_world = None
    crit_wall = None
    if best_dir is not None and len(hpts):
        u_sky_all, v_sky_all = to_local_xy(hpts[:,0], hpts[:,1], ang)
        idx = {'E': np.argmax(u_sky_all), 'W': np.argmin(u_sky_all),
               'N': np.argmax(v_sky_all), 'S': np.argmin(v_sky_all)}[best_dir]
        crit_point_world = (hpts[idx,0], hpts[idx,1], h)
        crit_wall = best_dir

    return dict(
        ex=eu_w, wx=wu_w, ny=nv_w, sy=sv_w,
        hz=h,
        ew=eu_w-wu_w, ns=nv_w-sv_w,
        h=h,
        eMax=eu, wMax=-wu,
        wall_angle_deg=ang,
        crit_point=crit_point_world,
        crit_wall=crit_wall,
        sizing_mode='height_first',
    )

def compute_hadec_from_altaz(alt_deg, az_deg, lat_deg):
    """Inverse of compute_altitude/compute_azimuth: given a real sky
    position (Alt, Az) and observer latitude, return the (HA, Dec) of
    that point. Used to walk the horizon chart's azimuth axis and ask
    'what pose would the mount need for this exact (az, alt)?'"""
    alt = np.radians(alt_deg); az = np.radians(az_deg); lat = np.radians(lat_deg)
    sin_dec = np.sin(alt)*np.sin(lat) + np.cos(alt)*np.cos(lat)*np.cos(az)
    dec = np.arcsin(np.clip(sin_dec, -1., 1.))
    cos_dec = np.cos(dec)
    safe_cos_dec = np.where(np.abs(cos_dec) < 1e-6, 1e-6, cos_dec)
    cos_ha = (np.sin(alt) - np.sin(lat)*sin_dec) / (np.cos(lat)*safe_cos_dec)
    sin_ha = -np.sin(az)*np.cos(alt) / safe_cos_dec
    ha = np.arctan2(sin_ha, np.clip(cos_ha, -1., 1.))
    return np.degrees(ha), np.degrees(dec)

def pose_wall_crossing_z(C, tAxis, rAxis, r, ex, wx, ny, sy, wall_angle_deg, n_ell=24):
    """For ONE pose, extend its tube outward and find the minimum Z at
    which it crosses whichever of the 4 (already-fixed) wall planes it
    actually reaches going forward. Returns None if it doesn't cross any
    wall going forward (shouldn't normally happen for a pier inside the
    box, but guarded for robustness)."""
    ang = wall_angle_deg
    dAxis2 = np.cross(tAxis, rAxis)
    phi     = np.linspace(0, 2*np.pi, n_ell, endpoint=False)
    cos_phi = np.cos(phi); sin_phi = np.sin(phi)
    Cu, Cv = to_local_xy(C[0], C[1], ang)
    tu, tv = to_local_xy(tAxis[0], tAxis[1], ang)
    ru, rv = to_local_xy(rAxis[0], rAxis[1], ang)
    du, dv = to_local_xy(dAxis2[0], dAxis2[1], ang)
    C_l = (Cu, Cv, C[2]); t_l = (tu, tv, tAxis[2])
    r_l = (ru, rv, rAxis[2]); d_l = (du, dv, dAxis2[2])
    walls = [(0, ex), (0, wx), (1, ny), (1, sy)]
    zmin = None
    for axis, wall_val in walls:
        ta = t_l[axis]
        if abs(ta) < 1e-9:
            continue
        rim    = r * (r_l[axis]*cos_phi + d_l[axis]*sin_phi)
        t_vals = (wall_val - C_l[axis] - rim) / ta
        valid  = t_vals > 0
        if not valid.any():
            continue
        z_vals = C_l[2] + t_l[2]*t_vals + r*(r_l[2]*cos_phi + d_l[2]*sin_phi)
        zc = z_vals[valid].min()
        if zc > 0:
            zmin = zc if zmin is None else min(zmin, zc)
    return zmin

def shed_effective_horizon_for_telescope(tel_p, pier_xy_world, lat_deg, box,
                                         wall_height, n_az=48, n_alt=30):
    """The ACCURATE per-telescope diagnostic: for each compass azimuth,
    the lowest altitude at which this specific telescope can actually
    point there without either (a) being in its own CW-up forbidden zone
    or (b) having its real tube geometry's sightline blocked by the
    already-fixed shed walls at wall_height. Both the direct and the
    meridian-flipped mechanical configuration are checked (a real GEM can
    reach most points either way), since only checking one, as an earlier
    version of this function did, made positions that only needed a flip
    look wrongly like they required a much higher altitude."""
    lat = np.radians(lat_deg)
    ex, wx, ny, sy = box['ex'], box['wx'], box['ny'], box['sy']
    ang = box.get('wall_angle_deg', 0.0)
    pa = tel_p['pa_len']; da = tel_p['dec_arm']; mh = tel_p['pier_h']
    td = tel_p['tube_diam']; ml = tel_p.get('meridian_limit', 45)
    r  = td / 2.

    def pose_clears(ha_deg, dec_deg):
        ha = np.radians(ha_deg); dec = np.radians(dec_deg)
        if not cw_up_ok(ha, ml):
            return False
        _, dAxis, tAxis, rAxis = get_frame(lat, ha, dec)
        J = junction_w(lat, pa, mh, pier_xy_world)
        C = J + dAxis*da + dAxis*(td/2.)
        zc = pose_wall_crossing_z(C, tAxis, rAxis, r, ex, wx, ny, sy, ang)
        return (zc is None) or (zc >= wall_height - 1e-6)

    az_grid        = np.linspace(0., 360., n_az, endpoint=False)
    alt_candidates = np.linspace(1., 89., n_alt)
    result_alt     = np.full(n_az, 90.0)
    for i, az in enumerate(az_grid):
        for alt in alt_candidates:
            ha_d, dec_d = compute_hadec_from_altaz(alt, az, lat_deg)
            ha_f  = ((ha_d + 360.) % 360.) - 180.   # ha_d + 180, wrapped to -180..180
            dec_f = 180. - dec_d
            if pose_clears(ha_d, dec_d) or pose_clears(ha_f, dec_f):
                result_alt[i] = alt
                break
    return az_grid, result_alt

def shed_wireframe(box):
    ex,wx = box['ex'],box['wx']; ny,sy = box['ny'],box['sy']; hz=box['hz']
    ang = box.get('wall_angle_deg', 0.0)
    corners_uv = [(ex,ny),(wx,ny),(wx,sy),(ex,sy)]
    corners_xy = [to_world_xy(u, v, ang) for u, v in corners_uv]
    pts = np.array([[x,y,0] for x,y in corners_xy] +
                    [[x,y,hz] for x,y in corners_xy], float)
    lines=[]
    for a,b in [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],
                [0,4],[1,5],[2,6],[3,7]]:
        lines+=[2,a,b]
    m=pv.PolyData(); m.points=pts; m.lines=np.array(lines)
    return m

def build_wall_panel_mesh(x0, y0, x1, y1, height, thickness):
    """A thin solid box representing one wall segment, from the floor up
    to `height`, running between two arbitrary world points. Building it
    from two endpoints (rather than assuming axis-aligned edges) means
    this works correctly for a shed rotated at any wall angle."""
    length = float(np.hypot(x1 - x0, y1 - y0))
    if length < 1.:
        return None
    angle = np.degrees(np.arctan2(y1 - y0, x1 - x0))
    panel = pv.Box(bounds=(-length/2., length/2., -thickness/2., thickness/2.,
                           0., height))
    panel.rotate_z(angle, point=(0., 0., 0.), inplace=True)
    panel.translate(((x0+x1)/2., (y0+y1)/2., 0.), inplace=True)
    return panel

def build_floor_mesh(corners_xy, thickness):
    """A thin solid slab matching the (possibly rotated) footprint
    polygon exactly, extruded downward from the floor plane — not a
    simple axis-aligned box, which would be the wrong shape/size for a
    rotated shed."""
    pts = np.array([[x, y, 0.] for x, y in corners_xy], float)
    n = len(pts)
    face = np.hstack([[n], list(range(n))])
    poly = pv.PolyData(pts, faces=face)
    return poly.extrude((0., 0., -thickness), capping=True)

def build_shed_solid_meshes(box, wall_height, wall_thickness, floor_thickness):
    """Solid wall panels (4) + a floor slab, in world coordinates, sized
    to exactly match the shed's actual footprint — suitable for STL
    export. This is distinct from shed_wireframe, which is edges only,
    used for the live 3D view display."""
    ang = box.get('wall_angle_deg', 0.0)
    ex, wx, ny, sy = box['ex'], box['wx'], box['ny'], box['sy']
    corners_uv = [(ex, ny), (wx, ny), (wx, sy), (ex, sy)]   # NE, NW, SW, SE
    corners_xy = [to_world_xy(u, v, ang) for u, v in corners_uv]
    edges = [(corners_xy[0], corners_xy[1]),   # north
             (corners_xy[1], corners_xy[2]),   # west
             (corners_xy[2], corners_xy[3]),   # south
             (corners_xy[3], corners_xy[0])]   # east
    walls = []
    for (x0, y0), (x1, y1) in edges:
        w = build_wall_panel_mesh(x0, y0, x1, y1, wall_height, wall_thickness)
        if w is not None:
            walls.append(w)
    floor = build_floor_mesh(corners_xy, floor_thickness)
    return walls, floor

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
        self._overlays = []     # list of (color, az_array, alt_array, label)
        self._markers  = []     # list of (color, az, alt, label) - current pose per telescope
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

    def set_overlays(self, overlays):
        """overlays: list of (color, az_array, alt_array, label) — extra
        read-only curves drawn on top of the editable geographic horizon,
        e.g. one per telescope showing the shed's own walls as an
        additional, position-specific obstruction. Pass [] to clear."""
        self._overlays = list(overlays)
        self._redraw()

    def set_markers(self, markers):
        """markers: list of (color, az, alt, label) — each telescope's
        current live pose, plotted as a point on the chart. Pass [] to
        clear."""
        self._markers = list(markers)
        self._redraw()

    def _redraw(self):
        self.ax.clear()
        self._style_axes()

        # Shaded obstruction zone
        self.ax.fill_between(self._az_grid, 0, self._alt_grid,
                             alpha=0.35, color='#884422')
        # Horizon curve
        self.ax.plot(self._az_grid, self._alt_grid,
                     color='#ff8844', linewidth=1.5, label='Geographic horizon',
                     zorder=3)

        # Read-only overlay curves (e.g. per-telescope shed-wall obstruction)
        for color, az, alt, label in self._overlays:
            self.ax.plot(az, alt, color=color, linewidth=1.3,
                         linestyle='--', label=label, zorder=4)
        if self._overlays:
            self.ax.legend(loc='upper right', fontsize=6, framealpha=0.6,
                           facecolor='#0e0e1a', labelcolor='#cccccc',
                           edgecolor='#333355')

        # Current-pose marker per telescope
        for color, az, alt, label in self._markers:
            alt_c = float(np.clip(alt, 0., 90.))
            self.ax.scatter([az], [alt_c], color=color, s=60, marker='*',
                            edgecolors='white', linewidths=0.6, zorder=6)
            txt = "{} ({:.0f}\u00b0)".format(label, alt) if alt < 0 else label
            self.ax.annotate(txt, (az, alt_c), textcoords='offset points',
                             xytext=(4, 4), fontsize=7, color=color, zorder=6)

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
# 2D top-down footprint view
# ─────────────────────────────────────────────────────────────────
FOOTPRINT_DARK_COLORS = dict(
    fig_bg='#0e0e1a', ax_bg='#0a0a18', text='#888888', grid='#1a1a33',
    spine='#333355', wall='#44ee66', wall_fill='#44ee66', dim='#aaffaa',
    compass='#ff8844', title='#aaffaa', marker_edge='white', label_bg='#0a0a18',
)
FOOTPRINT_LIGHT_COLORS = dict(
    fig_bg='white', ax_bg='white', text='#333333', grid='#cccccc',
    spine='#888888', wall='#228833', wall_fill='#228833', dim='#116622',
    compass='#cc5500', title='#116622', marker_edge='black', label_bg='white',
)

class FootprintCanvas(FigureCanvas):
    """Read-only top-down (bird's-eye) view of the shed footprint. Two
    reference frames are supported, chosen externally and passed to
    redraw(): 'compass' (true North/East — the shed rectangle is drawn
    rotated if the wall angle is non-zero) and 'shed' (wall-aligned —
    the shed rectangle is always axis-aligned; true North is shown via a
    small rotated compass arrow instead). Both use a plain, axes-aligned
    cartesian grid; only the content's orientation changes between modes.
    Shows pier-to-wall distance arrows and overall E-W/N-S dimensions,
    mirroring the equivalent annotations in the 3D view. The drawing logic
    is shared between the on-screen (dark) canvas and file export (which
    can use a separate light/white colour scheme), via _draw_content, so
    the exported image can never visually drift from what's on screen."""
    def __init__(self, parent=None):
        self.fig = Figure(figsize=(4.0, 3.5), facecolor=FOOTPRINT_DARK_COLORS['fig_bg'])
        super().__init__(self.fig)
        self.setParent(parent)
        self.ax = self.fig.add_subplot(111)
        self._last_args = None   # (box, cloud_by_tel, telescopes, frame, grid_spacing)
        self._style_axes(self.ax, 'compass', FOOTPRINT_DARK_COLORS, None)
        self.fig.tight_layout(pad=0.8)

    def _style_axes(self, ax, frame, colors, grid_spacing):
        ax.set_facecolor(colors['ax_bg'])
        ax.tick_params(colors=colors['text'], labelsize=8)
        for sp in ax.spines.values():
            sp.set_color(colors['spine'])
        if frame == 'shed':
            ax.set_xlabel('U — shed-local E/W (mm)', color=colors['text'], fontsize=8)
            ax.set_ylabel('V — shed-local N/S (mm)', color=colors['text'], fontsize=8)
        else:
            ax.set_xlabel('East (mm)', color=colors['text'], fontsize=8)
            ax.set_ylabel('North (mm)', color=colors['text'], fontsize=8)
        ax.grid(True, color=colors['grid'], linewidth=0.5)
        ax.set_aspect('equal', adjustable='datalim')
        if grid_spacing:
            from matplotlib.ticker import MultipleLocator
            ax.xaxis.set_major_locator(MultipleLocator(grid_spacing))
            ax.yaxis.set_major_locator(MultipleLocator(grid_spacing))
        # Fine grid spacing on a large footprint produces many x-tick labels
        # that collide if left horizontal; rotating them keeps them legible.
        # tick_params (rather than mutating tick Text objects directly) is
        # used because it survives the later relim()/autoscale_view() call,
        # which regenerates the actual tick labels.
        ax.tick_params(axis='x', labelrotation=45)

    def _draw_content(self, fig, ax, box, cloud_by_tel, telescopes, frame,
                      grid_spacing, colors):
        fig.set_facecolor(colors['fig_bg'])
        ax.clear()
        self._style_axes(ax, frame, colors, grid_spacing)

        if not box:
            ax.text(0.5, 0.5, "Compute envelope to see the footprint",
                    ha='center', va='center', color=colors['text'],
                    transform=ax.transAxes, fontsize=10)
            return

        ang = box.get('wall_angle_deg', 0.0)
        ex, wx, ny, sy = box['ex'], box['wx'], box['ny'], box['sy']

        def cloud_to_frame(x, y):
            return to_local_xy(x, y, ang) if frame == 'shed' else (x, y)
        def pt_to_frame(u, v):
            return (u, v) if frame == 'shed' else to_world_xy(u, v, ang)

        # Wall rectangle: naturally axis-aligned in shed-local (u,v);
        # rotated by the wall angle when drawn in the compass frame.
        corners_uv = [(ex, ny), (wx, ny), (wx, sy), (ex, sy), (ex, ny)]
        corners_xy = [pt_to_frame(u, v) for u, v in corners_uv]
        xs, ys = zip(*corners_xy)
        ax.plot(xs, ys, color=colors['wall'], linewidth=2, zorder=5)
        ax.fill(xs, ys, color=colors['wall_fill'], alpha=0.05, zorder=1)

        # Point-cloud footprint (top-down shadow) per telescope
        for tel in telescopes:
            cloud = cloud_by_tel.get(tel['id'])
            if cloud is None or len(cloud) == 0:
                continue
            cx, cy = cloud_to_frame(cloud[:,0], cloud[:,1])
            ax.scatter(cx, cy, s=2, color=tel['color'], alpha=0.15,
                      edgecolors='none', zorder=2)

        # Pier markers, labels, and pier-to-wall distance arrows
        for tel in telescopes:
            pier_u = float(tel['p']['pier_u']); pier_v = float(tel['p']['pier_v'])
            px, py = pt_to_frame(pier_u, pier_v)
            ax.scatter([px], [py], s=90, color=tel['color'], marker='o',
                      edgecolors=colors['marker_edge'], linewidths=1.0, zorder=6)
            ax.annotate("T{}".format(tel['id']), (px, py),
                       textcoords='offset points', xytext=(6, 6),
                       fontsize=8, color=tel['color'], fontweight='bold', zorder=6)

            for wname, wall_pt_uv, dist in [
                ('N', (pier_u, ny), ny - pier_v),
                ('S', (pier_u, sy), pier_v - sy),
                ('E', (ex, pier_v), ex - pier_u),
                ('W', (wx, pier_v), pier_u - wx),
            ]:
                if dist <= 1.:
                    continue
                wpx, wpy = pt_to_frame(*wall_pt_uv)
                ax.annotate('', xy=(wpx, wpy), xytext=(px, py),
                           arrowprops=dict(arrowstyle='-|>', color=tel['color'],
                                          lw=1.0, alpha=0.85), zorder=4)
                midx, midy = (px+wpx)/2., (py+wpy)/2.
                ax.text(midx, midy, "{:.0f}".format(dist), fontsize=6,
                       color=tel['color'], ha='center', va='center', zorder=6,
                       bbox=dict(boxstyle='round,pad=0.12', fc=colors['label_bg'],
                                ec='none', alpha=0.75))

        # Overall dimension lines (E-W, N-S), offset outside the rectangle
        off = max(200., 0.06 * max(box['ew'], box['ns']))
        ew_a, ew_b = pt_to_frame(wx, sy - off), pt_to_frame(ex, sy - off)
        ns_a, ns_b = pt_to_frame(ex + off, sy), pt_to_frame(ex + off, ny)
        ax.annotate('', xy=ew_b, xytext=ew_a,
                   arrowprops=dict(arrowstyle='<->', color=colors['dim'], lw=1.2), zorder=5)
        ax.text((ew_a[0]+ew_b[0])/2., (ew_a[1]+ew_b[1])/2.,
               "E-W: {:.2f}m".format(box['ew']/1000), fontsize=8,
               color=colors['dim'], ha='center', va='top', zorder=6)
        ax.annotate('', xy=ns_b, xytext=ns_a,
                   arrowprops=dict(arrowstyle='<->', color=colors['dim'], lw=1.2), zorder=5)
        ax.text((ns_a[0]+ns_b[0])/2., (ns_a[1]+ns_b[1])/2.,
               "N-S: {:.2f}m".format(box['ns']/1000), fontsize=8,
               color=colors['dim'], ha='left', va='center', zorder=6)

        ax.set_title("E-W: {:.2f} m   N-S: {:.2f} m   H: {:.2f} m".format(
            box['ew']/1000, box['ns']/1000, box.get('h', 0)/1000),
            color=colors['title'], fontsize=9)

        # Compass rose: trivial (points straight up) in compass frame;
        # rotated in shed frame to show which way true North actually is.
        ax.relim(); ax.autoscale_view()
        xlim = ax.get_xlim(); ylim = ax.get_ylim()
        nx, nvy = to_local_xy(0., 1., ang) if frame == 'shed' else (0., 1.)
        arrow_len = 0.08 * (ylim[1] - ylim[0])
        ax0 = xlim[0] + 0.08*(xlim[1]-xlim[0])
        ay0 = ylim[1] - 0.18*(ylim[1]-ylim[0])
        ax.annotate('', xy=(ax0+nx*arrow_len, ay0+nvy*arrow_len), xytext=(ax0, ay0),
                   arrowprops=dict(arrowstyle='-|>', color=colors['compass'], lw=1.5), zorder=7)
        ax.text(ax0+nx*arrow_len*1.4, ay0+nvy*arrow_len*1.4, 'N',
               color=colors['compass'], fontsize=9, fontweight='bold',
               ha='center', va='center', zorder=7)

    def redraw(self, box, cloud_by_tel, telescopes, frame='compass', grid_spacing=None):
        self._last_args = (box, cloud_by_tel, telescopes, frame, grid_spacing)
        self._draw_content(self.fig, self.ax, box, cloud_by_tel, telescopes,
                           frame, grid_spacing, FOOTPRINT_DARK_COLORS)
        self.fig.tight_layout(pad=0.8)
        self.draw()

    def export(self, path, white_bg=True, dpi=200):
        """Render the last-drawn content fresh into a standalone Figure
        (never touching the live on-screen canvas) and save it to path.
        Returns False if nothing has been drawn yet."""
        if self._last_args is None:
            return False
        box, cloud_by_tel, telescopes, frame, grid_spacing = self._last_args
        colors = FOOTPRINT_LIGHT_COLORS if white_bg else FOOTPRINT_DARK_COLORS
        export_fig = Figure(figsize=self.fig.get_size_inches() * 1.6,
                            facecolor=colors['fig_bg'])
        export_ax = export_fig.add_subplot(111)
        self._draw_content(export_fig, export_ax, box, cloud_by_tel, telescopes,
                           frame, grid_spacing, colors)
        export_fig.tight_layout(pad=1.0)
        export_fig.savefig(path, dpi=dpi, facecolor=export_fig.get_facecolor())
        return True

# ─────────────────────────────────────────────────────────────────
# Background worker
# ─────────────────────────────────────────────────────────────────
class EnvelopeWorker(QThread):
    # Emits (dict: telescope_id -> point cloud ndarray,
    #        list of all valid poses (C,tAxis,rAxis,r) across all telescopes,
    #        combined shed box)
    finished = pyqtSignal(object, object, object)

    def __init__(self, shed_p, telescopes, horizon,
                 sizing_mode='footprint_first', fixed_height=None):
        """telescopes: list of (tel_id, tel_params_dict, pier_world_xy).
        sizing_mode: 'footprint_first' (default) computes wall height from
        the mechanical-clearance footprint; 'height_first' fixes the wall
        height at fixed_height (mm) and computes the footprint needed for
        full sky clearance at that height instead."""
        super().__init__()
        self.shed_p       = dict(shed_p)
        self.telescopes   = [(tid, dict(p), tuple(pier_xy))
                              for tid, p, pier_xy in telescopes]
        self.horizon      = horizon
        self.sizing_mode  = sizing_mode
        self.fixed_height = fixed_height

    def run(self):
        clouds    = {}
        all_cloud = []
        all_poses = []
        for tid, p, pier_xy in self.telescopes:
            merged = dict(p)
            merged['lat_deg']   = self.shed_p['lat_deg']
            merged['ha_steps']  = self.shed_p['ha_steps']
            merged['dec_steps'] = self.shed_p['dec_steps']
            cloud, poses = build_envelope(merged, self.horizon, pier_xy)
            clouds[tid] = cloud
            if len(cloud):
                all_cloud.append(cloud)
            all_poses.extend(poses)

        combined = (np.concatenate(all_cloud, axis=0)
                    if all_cloud else np.zeros((0, 3)))
        wo  = {k: self.shed_p.get(k, 0) for k in
               ('wall_n', 'wall_s', 'wall_e', 'wall_w')}
        ang = self.shed_p.get('wall_angle_deg', 0)
        if self.sizing_mode == 'height_first' and self.fixed_height:
            box = compute_shed_from_height(combined, self.shed_p['margin'],
                                           all_poses, wo, ang, self.fixed_height)
        else:
            box = compute_shed(combined, self.shed_p['margin'], all_poses, wo, ang)
        self.finished.emit(clouds, all_poses, box)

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
        self.resize(1440, 920)
        self.p            = SHED_DEFAULTS.copy()   # shed-level params
        self.horizon      = HorizonProfile(flat_alt=float(self.p['alt_min']))
        self.telescopes   = []                     # list of telescope dicts
        self.next_tel_id  = 1
        self.cloud_by_tel = {}                      # tel_id -> point cloud
        self.all_poses    = []                       # all valid poses from last compute
        self.box          = None                    # combined shed box
        self.env_actors   = []
        self.worker       = None
        self._build_ui()
        self._setup_scene()
        self._add_telescope()          # start with one telescope
        self._update_horizon_plot()
        self._compute_envelope()

    # ── UI construction ──────────────────────────────────────────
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
        panel.setFixedWidth(440)
        panel.setMaximumWidth(440)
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
        self._scroll_layout = scroll_layout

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
        self._group = group   # reused by telescope blocks

        # ── Shed-level parameters ──────────────────────────────
        shed_header = QLabel("Shed")
        shed_header.setStyleSheet("color:#88aaff;font-size:13px;font-weight:bold;")
        scroll_layout.addWidget(shed_header)

        self.sliders = {}   # shed-level sliders only

        gb, w = group("Site", [
            ('lat_deg', 'Latitude (°)',       20,  70, self.p['lat_deg'], 1, 0.1),
            ('margin',  'Safety margin (mm)',  0, 500, self.p['margin'],  0, 1.0),
        ])
        self.sliders.update(w); scroll_layout.addWidget(gb)

        gb, w = group("Envelope quality", [
            ('ha_steps',  'HA samples',  12, 72, self.p['ha_steps'],  0, 1.0),
            ('dec_steps', 'Dec samples', 12, 48, self.p['dec_steps'], 0, 1.0),
        ])
        self.sliders.update(w); scroll_layout.addWidget(gb)

        gb, w = group("Wall positions (extra offset mm)", [
            ('wall_n', 'North wall',  0, 2000, self.p['wall_n'], 0, 1.0),
            ('wall_s', 'South wall',  0, 2000, self.p['wall_s'], 0, 1.0),
            ('wall_e', 'East wall',   0, 2000, self.p['wall_e'], 0, 1.0),
            ('wall_w', 'West wall',   0, 2000, self.p['wall_w'], 0, 1.0),
        ])
        self.sliders.update(w); scroll_layout.addWidget(gb)

        gb, w = group("Shed orientation", [
            ('wall_angle_deg', 'Wall angle (°)', -180, 180,
             self.p['wall_angle_deg'], 0, 1.0),
        ])
        self.sliders.update(w); scroll_layout.addWidget(gb)

        for key, sl in self.sliders.items():
            sl.connect(lambda val, k=key: self._on_shed_param_change(k, val))

        # ── Shed sizing mode ──────────────────────────────────────
        gb = QGroupBox("Shed sizing mode")
        gb.setStyleSheet(GRP_STYLE)
        vb = QVBoxLayout(gb)
        vb.setSpacing(3); vb.setContentsMargins(4,6,4,4)

        self.sizing_mode_group = QButtonGroup(gb)
        self.rb_footprint_first = QRadioButton("Footprint \u2192 Height (default)")
        self.rb_height_first    = QRadioButton("Height \u2192 Footprint")
        for rb in (self.rb_footprint_first, self.rb_height_first):
            rb.setStyleSheet("color:#cccccc; font-size:11px;")
        self.rb_footprint_first.setChecked(True)
        self.sizing_mode_group.addButton(self.rb_footprint_first, 0)
        self.sizing_mode_group.addButton(self.rb_height_first, 1)
        vb.addWidget(self.rb_footprint_first)

        self.sl_height_adjust = LabelledSlider('Adjust height (mm)', -300, 300, 0, 0, 1.0)
        self.sl_height_adjust.connect(self._on_height_adjust_changed)
        vb.addWidget(self.sl_height_adjust)

        vb.addWidget(self.rb_height_first)
        self.sl_fixed_height = LabelledSlider('Fixed wall height (mm)', 800, 4000, 1800, 0, 1.0)
        self.sl_fixed_height.setEnabled(False)
        self.sl_fixed_height.connect(self._on_fixed_height_changed)
        vb.addWidget(self.sl_fixed_height)

        hint = QLabel("Footprint \u2192 Height: size the footprint from mount "
                      "clearance, then compute the minimum height for full sky "
                      "clearance. Height \u2192 Footprint: fix the wall height "
                      "yourself (e.g. enough for the parking position) and let "
                      "the walls be pushed out as far as needed for sky "
                      "clearance at that height. Recompute after switching.")
        hint.setStyleSheet("color:#888888; font-size:10px;")
        hint.setWordWrap(True)
        vb.addWidget(hint)

        self.sizing_mode_group.buttonToggled.connect(self._on_sizing_mode_changed)
        scroll_layout.addWidget(gb)

        # ── Telescopes ──────────────────────────────────────────
        tel_header = QLabel("Telescopes")
        tel_header.setStyleSheet(
            "color:#88aaff;font-size:13px;font-weight:bold;margin-top:8px;")
        scroll_layout.addWidget(tel_header)

        self.tel_list_widget = QWidget()
        self.tel_list_layout = QVBoxLayout(self.tel_list_widget)
        self.tel_list_layout.setContentsMargins(0,0,0,0)
        self.tel_list_layout.setSpacing(6)
        scroll_layout.addWidget(self.tel_list_widget)

        self.btn_add_tel = QPushButton("+ Add telescope")
        self.btn_add_tel.setStyleSheet(
            "QPushButton{background:#223322;color:#aaffaa;font-size:11px;"
            "font-weight:bold;padding:6px;border-radius:4px;border:none;}"
            "QPushButton:hover{background:#335533;}")
        self.btn_add_tel.clicked.connect(lambda checked=False: self._add_telescope())
        scroll_layout.addWidget(self.btn_add_tel)

        scroll_layout.addStretch()
        panel_layout.addWidget(scroll)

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
        self.result_lbl.setFixedHeight(210)
        panel_layout.addWidget(self.result_lbl)

        root.addWidget(panel)

        # ── Main view: tabbed 3D / 2D footprint ────────────────
        self.view_tabs = QTabWidget()
        self.view_tabs.setStyleSheet("""
            QTabWidget::pane { border: none; background:#0a0a18; }
            QTabBar::tab { background:#1a1a2a; color:#aaaacc; padding:6px 16px;
                           font-size:11px; }
            QTabBar::tab:selected { background:#22243a; color:#ffffff; }
            QTabBar::tab:hover { background:#26284a; }
        """)

        self.vtk_widget = QtInteractor(self)
        self.vtk_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        view3d_tab = QWidget()
        view3d_layout = QVBoxLayout(view3d_tab)
        view3d_layout.setContentsMargins(4, 4, 4, 4)
        view3d_layout.setSpacing(4)

        stl_row = QHBoxLayout()
        scale_label = QLabel("Scale 1:")
        scale_label.setStyleSheet("color:#aaaacc; font-size:11px;")
        stl_row.addWidget(scale_label)
        self.sb_stl_scale = QSpinBox()
        self.sb_stl_scale.setRange(1, 500)
        self.sb_stl_scale.setValue(20)
        self.sb_stl_scale.setStyleSheet(
            "QSpinBox{background:#1a1a2a;color:#ffffff;font-size:11px;"
            "padding:2px 4px;border:1px solid #334;border-radius:3px;}")
        stl_row.addWidget(self.sb_stl_scale)
        stl_row.addSpacing(10)

        wallt_label = QLabel("Wall/floor thickness (mm, model scale):")
        wallt_label.setStyleSheet("color:#aaaacc; font-size:11px;")
        stl_row.addWidget(wallt_label)
        self.sb_stl_wall_thickness = QSpinBox()
        self.sb_stl_wall_thickness.setRange(1, 100)
        self.sb_stl_wall_thickness.setValue(3)
        self.sb_stl_wall_thickness.setStyleSheet(
            "QSpinBox{background:#1a1a2a;color:#ffffff;font-size:11px;"
            "padding:2px 4px;border:1px solid #334;border-radius:3px;}")
        stl_row.addWidget(self.sb_stl_wall_thickness)
        stl_row.addStretch()

        self.btn_export_stl = QPushButton("\U0001F5A8 Export 3D model (STL)\u2026")
        self.btn_export_stl.setStyleSheet(
            "QPushButton{background:#223322;color:#aaffaa;font-size:11px;"
            "padding:5px 10px;border-radius:4px;border:none;}"
            "QPushButton:hover{background:#335533;}")
        self.btn_export_stl.clicked.connect(self._export_stl)
        stl_row.addWidget(self.btn_export_stl)
        view3d_layout.addLayout(stl_row)

        view3d_layout.addWidget(self.vtk_widget, stretch=1)
        self.view_tabs.addTab(view3d_tab, "3D View")

        footprint_tab = QWidget()
        footprint_layout = QVBoxLayout(footprint_tab)
        footprint_layout.setContentsMargins(4, 4, 4, 4)
        footprint_layout.setSpacing(4)

        frame_row = QHBoxLayout()
        frame_label = QLabel("Reference frame:")
        frame_label.setStyleSheet("color:#aaaacc; font-size:11px;")
        frame_row.addWidget(frame_label)
        self.footprint_frame_group = QButtonGroup(footprint_tab)
        self.rb_frame_compass = QRadioButton("True N/E (compass)")
        self.rb_frame_shed    = QRadioButton("Wall-aligned (shed-local)")
        for rb in (self.rb_frame_compass, self.rb_frame_shed):
            rb.setStyleSheet("color:#cccccc; font-size:11px;")
        self.rb_frame_compass.setChecked(True)
        self.footprint_frame_group.addButton(self.rb_frame_compass, 0)
        self.footprint_frame_group.addButton(self.rb_frame_shed, 1)
        self.footprint_frame_group.buttonToggled.connect(self._on_footprint_frame_changed)
        frame_row.addWidget(self.rb_frame_compass)
        frame_row.addWidget(self.rb_frame_shed)
        frame_row.addStretch()
        footprint_layout.addLayout(frame_row)

        export_row = QHBoxLayout()
        grid_label = QLabel("Grid spacing (mm):")
        grid_label.setStyleSheet("color:#aaaacc; font-size:11px;")
        export_row.addWidget(grid_label)
        self.sb_grid_spacing = QSpinBox()
        self.sb_grid_spacing.setRange(50, 5000)
        self.sb_grid_spacing.setSingleStep(50)
        self.sb_grid_spacing.setValue(500)
        self.sb_grid_spacing.setStyleSheet(
            "QSpinBox{background:#1a1a2a;color:#ffffff;font-size:11px;"
            "padding:2px 4px;border:1px solid #334;border-radius:3px;}")
        self.sb_grid_spacing.valueChanged.connect(self._on_footprint_grid_changed)
        export_row.addWidget(self.sb_grid_spacing)
        export_row.addSpacing(12)

        self.chk_footprint_white_bg = QCheckBox("White background for export")
        self.chk_footprint_white_bg.setChecked(True)
        self.chk_footprint_white_bg.setStyleSheet("color:#cccccc; font-size:11px;")
        export_row.addWidget(self.chk_footprint_white_bg)
        export_row.addStretch()

        self.btn_save_footprint = QPushButton("\U0001F4BE Save image\u2026")
        self.btn_save_footprint.setStyleSheet(
            "QPushButton{background:#223322;color:#aaffaa;font-size:11px;"
            "padding:5px 10px;border-radius:4px;border:none;}"
            "QPushButton:hover{background:#335533;}")
        self.btn_save_footprint.clicked.connect(self._save_footprint_image)
        export_row.addWidget(self.btn_save_footprint)
        footprint_layout.addLayout(export_row)

        self.footprint_canvas = FootprintCanvas()
        footprint_layout.addWidget(self.footprint_canvas, stretch=1)
        self.view_tabs.addTab(footprint_tab, "2D Footprint")

        # ── Mount / Optics tab: one block per telescope, grouped here
        # instead of in the left panel, since these are set once and
        # rarely touched again. ─────────────────────────────────────
        mount_tab = QWidget()
        mount_tab_outer = QVBoxLayout(mount_tab)
        mount_tab_outer.setContentsMargins(0, 0, 0, 0)
        mount_scroll = QScrollArea()
        mount_scroll.setWidgetResizable(True)
        mount_scroll.setFrameShape(QFrame.NoFrame)
        mount_scroll.setStyleSheet("background:#1a1a2a; border:none;")
        mount_scroll_content = QWidget()
        mount_scroll_content.setStyleSheet("background:#1a1a2a;")
        self.mount_tab_layout = QVBoxLayout(mount_scroll_content)
        self.mount_tab_layout.setContentsMargins(8, 8, 8, 8)
        self.mount_tab_layout.setSpacing(8)
        self.mount_tab_layout.addStretch()
        mount_scroll.setWidget(mount_scroll_content)
        mount_tab_outer.addWidget(mount_scroll)
        self.view_tabs.addTab(mount_tab, "Mount / Optics")

        right_layout.addWidget(self.view_tabs, stretch=1)

        # ── Horizon panel (below main view) ─────────────────────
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
        self.btn_export_wall_horizons = QPushButton("Export wall horizons\u2026")
        self.btn_export_wall_horizons.setStyleSheet(
            BTN.format(bg='#223322', fg='#aaffaa', hov='#335533'))
        self.btn_export_wall_horizons.setToolTip(
            "One Skychart/Cartes du Ciel-format horizon file per telescope, "
            "for the shed's own walls at the current wall height.")
        self.btn_export_wall_horizons.clicked.connect(self._export_wall_horizons)
        hz_ctrl.addWidget(self.btn_export_wall_horizons)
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

    # ── Telescope block UI ───────────────────────────────────────
    def _build_telescope_block(self, tel):
        """Position, Orientation, and the live Alt/Az status — the
        controls actually adjusted day to day. Mount and Telescope
        dimensions (set once, rarely touched again) live in a separate
        block built by _build_mount_block, shown in the top-level
        'Mount / Optics' tab instead of here, so this panel stays short
        even with several telescopes."""
        sliders = tel['sliders']
        color = tel['color']
        gb = QGroupBox("●  Telescope {}".format(tel['id']))
        gb.setStyleSheet("""
            QGroupBox {{
                color:#aaaacc; font-size:12px; font-weight:bold;
                border:2px solid {c}; border-radius:5px;
                margin-top:8px; padding-top:6px; background:#16162a;
            }}
            QGroupBox::title {{ subcontrol-origin:margin; left:8px; color:{c}; }}
        """.format(c=color))
        vb = QVBoxLayout(gb)
        vb.setSpacing(2); vb.setContentsMargins(4,6,4,4)

        rm_row = QHBoxLayout()
        rm_row.addStretch()
        btn_rm = QPushButton("✕ Remove")
        btn_rm.setStyleSheet(
            "QPushButton{background:#442222;color:#ffaaaa;font-size:10px;"
            "padding:3px 8px;border-radius:3px;border:none;}"
            "QPushButton:hover{background:#663333;}")
        btn_rm.clicked.connect(lambda checked=False, tid=tel['id']: self._remove_telescope(tid))
        rm_row.addWidget(btn_rm)
        vb.addLayout(rm_row)

        def sub(label_txt, defs):
            lbl = QLabel(label_txt)
            lbl.setStyleSheet(
                "color:{c}; font-size:10px; font-weight:bold; margin-top:4px;".format(c=color))
            vb.addWidget(lbl)
            for key,label,vmin,vmax,val,dec,scale in defs:
                sl = LabelledSlider(label, vmin, vmax, val, dec, scale)
                vb.addWidget(sl)
                sliders[key] = sl

        p = tel['p']
        sub("Position (shed-local, mm)", [
            ('pier_u', 'U (E/W in shed)', -5000, 5000, p['pier_u'], 0, 1.0),
            ('pier_v', 'V (N/S in shed)', -5000, 5000, p['pier_v'], 0, 1.0),
        ])
        sub("Orientation", [
            ('pose_ha_deg',  'Hour angle (°)',   -180,180, p['pose_ha_deg'],  0, 1.0),
            ('pose_dec_deg', 'Declination (°)',   -180,180, p['pose_dec_deg'], 0, 1.0),
        ])
        alt_lbl = QLabel("Alt: --    Az: --")
        alt_lbl.setStyleSheet(
            "color:#ffdd88; font-size:11px; font-weight:bold;"
            "padding:3px 5px; background:#1a1400; border-radius:4px;")
        alt_lbl.setWordWrap(True)
        vb.addWidget(alt_lbl)
        tel['alt_lbl'] = alt_lbl

        return gb

    def _build_mount_block(self, tel):
        """Mount and Telescope dimensions for one telescope, shown in the
        top-level 'Mount / Optics' tab (not the left panel). Adds its
        sliders into the SAME tel['sliders'] dict _build_telescope_block
        uses, so every other part of the app (compute, save/load config)
        keeps working with one flat per-telescope slider dict regardless
        of which panel a given control physically lives in."""
        sliders = tel['sliders']
        color = tel['color']
        gb = QGroupBox("●  Telescope {} — Mount / Optics".format(tel['id']))
        gb.setStyleSheet("""
            QGroupBox {{
                color:#aaaacc; font-size:12px; font-weight:bold;
                border:2px solid {c}; border-radius:5px;
                margin-top:8px; padding-top:6px; background:#16162a;
            }}
            QGroupBox::title {{ subcontrol-origin:margin; left:8px; color:{c}; }}
        """.format(c=color))
        gb.setMaximumWidth(420)   # match the left panel's slider width instead
                                  # of stretching across this much wider tab
        vb = QVBoxLayout(gb)
        vb.setSpacing(2); vb.setContentsMargins(4,6,4,4)

        def sub(label_txt, defs):
            lbl = QLabel(label_txt)
            lbl.setStyleSheet(
                "color:{c}; font-size:10px; font-weight:bold; margin-top:4px;".format(c=color))
            vb.addWidget(lbl)
            for key,label,vmin,vmax,val,dec,scale in defs:
                sl = LabelledSlider(label, vmin, vmax, val, dec, scale)
                vb.addWidget(sl)
                sliders[key] = sl

        p = tel['p']
        sub("Mount", [
            ('pier_h',         'Pier height (mm)',   400,1800, p['pier_h'],         0, 1.0),
            ('pa_len',         'Polar axis (mm)',     150, 500, p['pa_len'],         0, 1.0),
            ('ra_axis_diam',   'RA axis diam (mm)',    20, 150, p['ra_axis_diam'],   0, 1.0),
            ('dec_arm',        'DEC arm (mm)',         50, 600, p['dec_arm'],         0, 1.0),
            ('dec_axis_diam',  'DEC axis diam (mm)',   15, 120, p['dec_axis_diam'],  0, 1.0),
            ('cw_shaft',       'CW shaft (mm)',       200, 800, p['cw_shaft'],        0, 1.0),
            ('cw_diam',        'CW diameter (mm)',     80, 350, p['cw_diam'],         0, 1.0),
            ('cw_pos',         'CW position (%)',      10,  95, p['cw_pos'],          0, 1.0),
            ('meridian_limit', 'CW-up max angle (°)',   0,  90, p['meridian_limit'],  0, 1.0),
        ])
        sub("Telescope dimensions", [
            ('tube_len',  'Tube length (mm)',   800,3000, p['tube_len'],  0, 1.0),
            ('tube_diam', 'Tube diameter (mm)', 100, 700, p['tube_diam'], 0, 1.0),
            ('balance',   'Balance from front', 100,1900, p['balance'],   0, 1.0),
        ])

        return gb

    # ── Telescope management ──────────────────────────────────────
    def _get_tel(self, tid):
        return next((t for t in self.telescopes if t['id'] == tid), None)

    def _add_telescope(self, init=None):
        tid = self.next_tel_id
        self.next_tel_id += 1
        color = TELESCOPE_COLORS[(tid - 1) % len(TELESCOPE_COLORS)]
        p = TELESCOPE_DEFAULTS.copy()
        # Stagger default position along the shed's u-axis so a newly
        # added telescope doesn't start out coincident with an existing one.
        p['pier_u'] = float(len(self.telescopes) * 1800.0)
        p['pier_v'] = 0.0
        if init:
            p.update({k: v for k, v in init.items() if k in TELESCOPE_DEFAULTS})
        tel = dict(id=tid, p=p, color=color, mount_meshes=[], pose_actors=[], sliders={})
        gb = self._build_telescope_block(tel)
        tel['group'] = gb
        mount_gb = self._build_mount_block(tel)
        tel['mount_group'] = mount_gb

        # Both blocks share the same tel['sliders'] dict; connect everything
        # here, once, now that both builders have finished populating it.
        for key, sl in tel['sliders'].items():
            if key in ('pose_ha_deg', 'pose_dec_deg'):
                sl.connect(lambda val, t=tid: self._on_pose_change(t, val))
            else:
                sl.connect(lambda val, t=tid, k=key: self._on_tel_param_change(t, k, val))

        self.telescopes.append(tel)
        self.tel_list_layout.addWidget(gb)
        if hasattr(self, 'mount_tab_layout'):
            # Keep the trailing stretch last.
            self.mount_tab_layout.insertWidget(self.mount_tab_layout.count() - 1,
                                               mount_gb, alignment=Qt.AlignLeft)
        self._update_alt_label(tel)
        if hasattr(self, 'vtk_widget'):
            self._init_mount_for(tel)
        if hasattr(self, 'hz_canvas'):
            self._update_sky_markers()
        self._renumber_telescopes()
        return tel

    def _apply_telescope_style(self, tel):
        """Border/title colour for both of a telescope's group boxes (the
        left-panel Position/Pose block and the Mount/Optics tab block)."""
        style = """
            QGroupBox {{
                color:#aaaacc; font-size:12px; font-weight:bold;
                border:2px solid {c}; border-radius:5px;
                margin-top:8px; padding-top:6px; background:#16162a;
            }}
            QGroupBox::title {{ subcontrol-origin:margin; left:8px; color:{c}; }}
        """.format(c=tel['color'])
        tel['group'].setStyleSheet(style)
        if 'mount_group' in tel:
            tel['mount_group'].setStyleSheet(style)

    def _renumber_telescopes(self):
        """Both the displayed panel titles AND the colour used everywhere
        (3D tube/CW, point-cloud, wall arrows, horizon overlay, sky
        marker) are now tied to on-screen POSITION, not the internal id
        (which stays stable, never recycled, only as a dict key for
        cloud_by_tel/pose tracking). Without this, removing an early
        telescope and adding a new one could leave a telescope's title
        and its actual rendered colour out of sync with each other."""
        for i, tel in enumerate(self.telescopes):
            tel['group'].setTitle("\u25cf  Telescope {}".format(i + 1))
            if 'mount_group' in tel:
                tel['mount_group'].setTitle(
                    "\u25cf  Telescope {} \u2014 Mount / Optics".format(i + 1))
            new_color = TELESCOPE_COLORS[i % len(TELESCOPE_COLORS)]
            if tel['color'] != new_color:
                tel['color'] = new_color
                self._apply_telescope_style(tel)
                if hasattr(self, 'vtk_widget'):
                    self._refresh_mount_actors(tel)
        if hasattr(self, 'hz_canvas'):
            self._update_sky_markers()
        self._redraw_footprint_canvas()

    def _refresh_mount_actors(self, tel):
        """Fully recreate this telescope's 3D actors (rather than just
        updating point positions, which is what _draw_mount_for does for
        performance) — needed when its colour itself has changed, since
        VTK actors don't pick up a new colour from a mesh-points update."""
        for a in tel.get('pose_actors', []):
            if a:
                try: self.vtk_widget.remove_actor(a)
                except Exception: pass
        tel['mount_meshes'] = []
        tel['pose_actors']  = []
        self._init_mount_for(tel)

    def _remove_telescope(self, tid, force=False):
        if not force and len(self.telescopes) <= 1:
            QMessageBox.information(self, "Cannot remove",
                                    "At least one telescope is required.")
            return
        idx = next((i for i, t in enumerate(self.telescopes) if t['id'] == tid), None)
        if idx is None:
            return
        tel = self.telescopes.pop(idx)
        for a in tel.get('pose_actors', []):
            if a:
                try: self.vtk_widget.remove_actor(a)
                except Exception: pass
        self.cloud_by_tel.pop(tid, None)
        tel['group'].setParent(None)
        tel['group'].deleteLater()
        if 'mount_group' in tel:
            tel['mount_group'].setParent(None)
            tel['mount_group'].deleteLater()
        if hasattr(self, 'hz_canvas'):
            self._update_sky_markers()
        self._renumber_telescopes()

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
        pl.camera_position = [(6000,-8000,4500),(0,0,1200),(0,0,1)]
        try:
            from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTerrain
            pl.interactor.SetInteractorStyle(vtkInteractorStyleTerrain())
        except Exception:
            pass

    # ── Mount (per telescope) ────────────────────────────────────
    def _merged_params(self, tel):
        m = dict(tel['p'])
        m['lat_deg'] = self.p['lat_deg']
        return m

    def _pier_world_xy(self, tel):
        return to_world_xy(float(tel['p']['pier_u']), float(tel['p']['pier_v']),
                           float(self.p.get('wall_angle_deg', 0)))

    def _init_mount_for(self, tel):
        pl = self.vtk_widget
        pier_xy = self._pier_world_xy(tel)
        meshes, actors = [], []
        for mesh,color,opacity in build_mount_meshes(
                self._merged_params(tel), pier_xy, tel['color']):
            if mesh is None:
                meshes.append(None); actors.append(None)
                continue
            ug = mesh.extract_surface(algorithm='dataset_surface')
            a  = pl.add_mesh(ug,color=color,opacity=opacity,smooth_shading=True)
            meshes.append(ug); actors.append(a)
        tel['mount_meshes'] = meshes
        tel['pose_actors']  = actors

    def _draw_mount_for(self, tel):
        pier_xy = self._pier_world_xy(tel)
        meshes = tel.get('mount_meshes', [])
        for i,(mesh,color,opacity) in enumerate(build_mount_meshes(
                self._merged_params(tel), pier_xy, tel['color'])):
            old = meshes[i] if i < len(meshes) else None
            if old is None or mesh is None: continue
            new_surf = mesh.extract_surface(algorithm='dataset_surface')
            if new_surf.n_points == old.n_points:
                old.points[:] = new_surf.points
                old.Modified()
            else:
                a = tel['pose_actors'][i]
                if a:
                    try: self.vtk_widget.remove_actor(a)
                    except Exception: pass
                a = self.vtk_widget.add_mesh(new_surf,color=color,
                                             opacity=opacity,smooth_shading=True)
                tel['mount_meshes'][i] = new_surf
                tel['pose_actors'][i]  = a
        self.vtk_widget.render()

    def _draw_mount(self):
        for tel in self.telescopes:
            self._draw_mount_for(tel)

    # ── Envelope ──────────────────────────────────────────────
    def _draw_envelope(self):
        pl = self.vtk_widget
        for a in self.env_actors:
            try: pl.remove_actor(a)
            except Exception: pass
        self.env_actors.clear()

        for tel in self.telescopes:
            cloud = self.cloud_by_tel.get(tel['id'])
            if cloud is None or len(cloud) == 0:
                continue
            color = tel['color']
            a = pl.add_mesh(pv.PolyData(cloud.astype(np.float32)),
                            color=color,point_size=3,
                            render_points_as_spheres=True,opacity=0.18)
            self.env_actors.append(a)
            shadow=cloud.copy().astype(np.float32); shadow[:,2]=2.
            a = pl.add_mesh(pv.PolyData(shadow),color=color,
                            point_size=3,render_points_as_spheres=True,opacity=0.45)
            self.env_actors.append(a)

        box = self.box
        if box:
            ang = box.get('wall_angle_deg', 0.0)
            sizing_mode = box.get('sizing_mode', 'footprint_first')
            eff_h, adjust = self._effective_wall_height(box)

            box_display = dict(box); box_display['hz'] = eff_h
            a = pl.add_mesh(shed_wireframe(box_display),color='#44ee66',line_width=2)
            self.env_actors.append(a)
            corners_uv = [(box['ex'],box['ny']),(box['wx'],box['ny']),
                          (box['wx'],box['sy']),(box['ex'],box['sy'])]
            corners_xy = [to_world_xy(u,v,ang) for u,v in corners_uv]
            fp=np.array([[x,y,3] for x,y in corners_xy],float)
            fl=pv.PolyData(); fl.points=fp
            fl.lines=np.array([2,0,1,2,1,2,2,2,3,2,3,0])
            a=pl.add_mesh(fl,color='#aaffaa',line_width=3)
            self.env_actors.append(a)
            cu=(box['ex']+box['wx'])/2.; cv=(box['ny']+box['sy'])/2.
            lbl_ew_x, lbl_ew_y = to_world_xy(cu, box['sy']-400, ang)
            lbl_ns_x, lbl_ns_y = to_world_xy(box['ex']+400, cv, ang)
            lbl_h_x,  lbl_h_y  = to_world_xy(box['ex']+400, box['ny'], ang)
            h_txt = "H: {:.2f}m".format(eff_h/1000)
            if sizing_mode == 'height_first':
                h_txt += " (fixed)"
            elif abs(adjust) > 1e-6:
                h_txt += " ({:+.0f}mm)".format(adjust)
            for pt,txt in [
                ([lbl_ew_x,lbl_ew_y,5],   "E-W: {:.2f}m".format(box['ew']/1000)),
                ([lbl_ns_x,lbl_ns_y,5],   "N-S: {:.2f}m".format(box['ns']/1000)),
                ([lbl_h_x,lbl_h_y,eff_h/2], h_txt),
            ]:
                a=pl.add_point_labels([np.array(pt,dtype=float)],[txt],
                                      font_size=13,text_color='#aaffaa',
                                      bold=True,show_points=False)
                self.env_actors.append(a)

            # Red marker at the point that's driving the constraint: in the
            # default mode, the point that sets the required wall height;
            # in height-first mode, the point that pushed a wall's position
            # out beyond plain mechanical clearance, for this fixed height.
            if box.get('crit_point') is not None:
                cx, cy, cz = box['crit_point']
                marker = pv.Sphere(radius=60., center=(cx, cy, cz))
                a = pl.add_mesh(marker, color='#ff3333')
                self.env_actors.append(a)
                if sizing_mode == 'height_first':
                    marker_txt = "Sky-clearance point ({} wall) at fixed H".format(
                        box.get('crit_wall', '?'))
                else:
                    marker_txt = "Max-height point ({} wall): {:.2f}m".format(
                        box.get('crit_wall', '?'), cz/1000)
                a = pl.add_point_labels(
                    [np.array([cx, cy, cz], dtype=float)],
                    [marker_txt],
                    font_size=13, text_color='#ff5555',
                    bold=True, show_points=False)
                self.env_actors.append(a)

            # Pier-to-wall arrows at floor level (Z=10), one set per
            # telescope, drawn in that telescope's colour. Each arrow runs
            # perpendicular to its wall FROM THAT TELESCOPE'S OWN pier
            # position (in shed-local u,v), not from the shed origin.
            zh = 10.
            lbl_u, lbl_v   = to_world_xy(200., 0., ang)
            lbl_u2, lbl_v2 = to_world_xy(0., 200., ang)
            for tel in self.telescopes:
                pier_u = float(tel['p']['pier_u'])
                pier_v = float(tel['p']['pier_v'])
                pier_x, pier_y = self._pier_world_xy(tel)
                pier = np.array([pier_x, pier_y, zh])
                arrow_color = tel['color']

                # Wall points directly "in front of" this telescope's own
                # pier: same u as the pier for N/S walls, same v for E/W.
                n_wx, n_wy = to_world_xy(pier_u, box['ny'], ang)
                s_wx, s_wy = to_world_xy(pier_u, box['sy'], ang)
                e_wx, e_wy = to_world_xy(box['ex'], pier_v, ang)
                w_wx, w_wy = to_world_xy(box['wx'], pier_v, ang)

                for wall_pt, label_offset, txt in [
                    (np.array([n_wx, n_wy, zh]), np.array([lbl_u, lbl_v, 0.]),
                     "T{}→N {:.0f}mm".format(tel['id'], box['ny']-pier_v)),
                    (np.array([s_wx, s_wy, zh]), np.array([lbl_u, lbl_v, 0.]),
                     "T{}→S {:.0f}mm".format(tel['id'], pier_v-box['sy'])),
                    (np.array([e_wx, e_wy, zh]), np.array([lbl_u2, lbl_v2, 0.]),
                     "T{}→E {:.0f}mm".format(tel['id'], box['ex']-pier_u)),
                    (np.array([w_wx, w_wy, zh]), np.array([lbl_u2, lbl_v2, 0.]),
                     "T{}→W {:.0f}mm".format(tel['id'], pier_u-box['wx'])),
                ]:
                    direction = wall_pt - pier
                    length    = np.linalg.norm(direction)
                    if length < 1.: continue
                    arrow = pv.Arrow(start=pier, direction=direction,
                                     tip_length=0.06, tip_radius=0.025,
                                     shaft_radius=0.008, scale=length)
                    a = pl.add_mesh(arrow, color=arrow_color)
                    self.env_actors.append(a)
                    mid = (pier + wall_pt) / 2. + label_offset
                    a = pl.add_point_labels([mid], [txt],
                                            font_size=11, text_color=arrow_color,
                                            bold=True, show_points=False)
                    self.env_actors.append(a)

            surface = box['ew'] * box['ns'] / 1e6   # m²
            n_tel = len(self.telescopes)
            mode_txt = ("Mode: fixed height \u2192 footprint" if sizing_mode == 'height_first'
                        else "Mode: footprint \u2192 height")
            txt=("E-W width:    {:.2f} m\n"
                 "N-S depth:    {:.2f} m\n"
                 "Surface:      {:.2f} m²\n"
                 "Clear height: {:.2f} m{}\n"
                 "{}\n"
                 "{} telescope(s) — coloured envelopes/tubes in the 3D\n"
                 "view identify which is which; rotate the view to check\n"
                 "visually that no two overlap.").format(
                box['ew']/1000, box['ns']/1000, surface, eff_h/1000,
                " ({:+.0f}mm manual)".format(adjust) if abs(adjust) > 1e-6 else "",
                mode_txt, n_tel)
            if abs(ang) > 1e-6:
                txt+="\nWalls rotated {:+.0f}° from true N/E".format(ang)
            self.result_lbl.setText(txt)

            # Per-telescope shed-imposed horizon: the walls themselves
            # obstruct the sky differently for each telescope depending on
            # how close its pier is to each wall. Overlay these on the
            # horizon chart alongside the (shared) geographic horizon.
            # Uses the telescope's real mount kinematics (both mechanical
            # configurations) and the actual tube ray-cast against the
            # fixed wall box, not a crude straight-line approximation.
            box_for_overlay = box
            overlays = []
            for tel in self.telescopes:
                pier_xy = self._pier_world_xy(tel)
                az_ov, alt_ov = shed_effective_horizon_for_telescope(
                    tel['p'], pier_xy, self.p['lat_deg'], box_for_overlay, eff_h)
                overlays.append((tel['color'], az_ov, alt_ov,
                                 "T{} wall horizon".format(tel['id'])))
            self.hz_canvas.set_overlays(overlays)
        else:
            self.hz_canvas.set_overlays([])
        self._redraw_footprint_canvas()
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

    def _export_wall_horizons(self):
        """One Skychart/Cartes du Ciel-compatible local-horizon file per
        telescope, for the shed's own walls (not the geographic horizon,
        which _save_horizon already covers). Format per the official docs
        (ap-i.net/skychart/en/documentation/observatory): plain ASCII,
        one 'azimuth altitude' pair per line in degrees (0°=North), '.'
        as decimal separator, '#'-prefixed comment lines allowed."""
        if self.box is None:
            QMessageBox.information(self, "Nothing to export",
                                    "Compute the envelope first.")
            return
        directory = QFileDialog.getExistingDirectory(
            self, "Choose a folder for the wall-horizon files")
        if not directory:
            return
        eff_h, _ = self._effective_wall_height(self.box)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            saved = []
            for tel in self.telescopes:
                pier_xy = self._pier_world_xy(tel)
                az, alt = shed_effective_horizon_for_telescope(
                    tel['p'], pier_xy, self.p['lat_deg'], self.box, eff_h,
                    n_az=180, n_alt=60)
                # Close the loop at 360° (== 0°) for a clean, continuous line.
                az  = np.append(az, 360.0)
                alt = np.append(alt, alt[0])
                fname = "wall_horizon_T{}.txt".format(tel['id'])
                path = os.path.join(directory, fname)
                with open(path, 'w') as f:
                    f.write("# Wall horizon for Telescope {} — generated by "
                            "AstroShed\n".format(tel['id']))
                    f.write("# Skychart / Cartes du Ciel local horizon file: "
                            "az_deg alt_deg pairs, azimuth 0deg = North\n")
                    f.write("# Wall height: {:.2f} m\n".format(eff_h/1000.))
                    for a, h in zip(az, alt):
                        f.write("{:.1f} {:.2f}\n".format(a, h))
                saved.append(fname)
        except Exception as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Export error", str(e))
            return
        QApplication.restoreOverrideCursor()
        QMessageBox.information(
            self, "Exported",
            "Saved {} wall-horizon file(s) to:\n{}\n\n{}".format(
                len(saved), directory, "\n".join(saved)))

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
        for tel in self.telescopes:
            self._update_alt_label(tel)

    def _on_altmin_change(self, val):
        self.p['alt_min'] = val
        if self.horizon.is_flat():
            self.horizon.set_flat(val)
            self._update_horizon_plot()

    # ── Callbacks ─────────────────────────────────────────────
    def _update_alt_label(self, tel):
        p   = tel['p']
        ha  = float(p['pose_ha_deg'])
        dec = float(p['pose_dec_deg'])
        lat = float(self.p['lat_deg'])
        alt = compute_altitude(ha, dec, lat)
        az  = compute_azimuth(ha, dec, lat)
        min_alt = float(self.horizon.min_alt(az))
        below = alt < min_alt
        color = "#ff6666" if below else "#ffdd88"
        warn  = "  ⚠ below horizon" if below else ""
        ha_deg = ((ha + 180.) % 360.) - 180.  # normalise to -180..+180
        ml     = float(p.get('meridian_limit', 45))
        lo = -(180.0 - ml); hi = -ml
        cw_str = ""
        if lo <= ha_deg <= hi:
            cw_str = "  ⚠ CW-up forbidden!"
            color  = "#ff6666"
        elif -ml < ha_deg < 0:
            cw_str = "  CW approaching ({:.0f}°, limit {:.0f}°)".format(ha_deg, -ml)
        tel['alt_lbl'].setStyleSheet(
            "color:"+color+";font-size:11px;font-weight:bold;"
            "padding:3px 5px;background:#1a1400;border-radius:4px;")
        tel['alt_lbl'].setText(
            "Alt:{:+.1f}°  Az:{:.1f}°  Hz:{:.1f}°{}{}".format(
                alt, az, min_alt, warn, cw_str))

    def _update_sky_markers(self):
        markers = []
        lat = float(self.p['lat_deg'])
        for tel in self.telescopes:
            ha  = float(tel['p']['pose_ha_deg'])
            dec = float(tel['p']['pose_dec_deg'])
            alt = compute_altitude(ha, dec, lat)
            az  = compute_azimuth(ha, dec, lat)
            markers.append((tel['color'], az, alt, "T{}".format(tel['id'])))
        self.hz_canvas.set_markers(markers)

    def _effective_wall_height(self, box):
        """Returns (eff_h, adjust): the wall height actually shown/used —
        exactly the user's fixed choice in Height->Footprint mode, or the
        computed minimum plus the small +/- slider in Footprint->Height
        mode. Shared by the 3D view, results text, and STL export so they
        never disagree with each other."""
        sizing_mode = box.get('sizing_mode', 'footprint_first')
        if sizing_mode == 'height_first':
            return box['h'], 0.0
        adjust = float(self.sl_height_adjust.value())
        return box['h'] + adjust, adjust

    def _export_stl(self):
        if self.box is None:
            QMessageBox.information(self, "Nothing to export",
                                    "Compute the envelope first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export 3D model", "", "STL files (*.stl);;All files (*)")
        if not path:
            return
        if not path.lower().endswith('.stl'):
            path += '.stl'

        try:
            scale = float(self.sb_stl_scale.value())              # 1:N
            thickness_model = float(self.sb_stl_wall_thickness.value())
            thickness_real  = thickness_model * scale   # so it prints at
                                                          # exactly thickness_model
                                                          # after scaling down
            eff_h, _ = self._effective_wall_height(self.box)

            walls, floor = build_shed_solid_meshes(
                self.box, eff_h, thickness_real, thickness_real)

            combined = pv.PolyData()
            for m in walls + [floor]:
                combined = combined.merge(m.extract_surface(algorithm='dataset_surface'))
            n_parts = len(walls) + 1
            for tel in self.telescopes:
                for mesh in tel.get('mount_meshes', []):
                    if mesh is None:
                        continue
                    combined = combined.merge(mesh)
                    n_parts += 1

            if combined.n_points == 0:
                QMessageBox.information(self, "Nothing to export",
                                        "Compute the envelope first.")
                return

            combined.points *= (1.0 / scale)
            combined.save(path)
            b = combined.bounds
            size_mm = (round(b[1]-b[0],1), round(b[3]-b[2],1), round(b[5]-b[4],1))
            QMessageBox.information(
                self, "Exported",
                "3D model saved to:\n{}\n\n{} parts merged, {} points.\n"
                "Printed size (X,Y,Z): {} mm — check this fits your printer bed.".format(
                    path, n_parts, combined.n_points, size_mm))
        except Exception as e:
            QMessageBox.warning(self, "Export error", str(e))

    def _redraw_footprint_canvas(self):
        if not hasattr(self, 'footprint_canvas'):
            return
        frame = 'shed' if self.rb_frame_shed.isChecked() else 'compass'
        spacing = self.sb_grid_spacing.value()
        self.footprint_canvas.redraw(self.box, self.cloud_by_tel, self.telescopes,
                                     frame, spacing)

    def _on_footprint_frame_changed(self, button, checked):
        if not checked:
            return
        self._redraw_footprint_canvas()

    def _on_footprint_grid_changed(self, val):
        self._redraw_footprint_canvas()

    def _save_footprint_image(self):
        if self.box is None:
            QMessageBox.information(self, "Nothing to save",
                                    "Compute the envelope first.")
            return
        path, selected_filter = QFileDialog.getSaveFileName(
            self, "Save 2D footprint", "",
            "PNG image (*.png);;PDF document (*.pdf);;SVG image (*.svg)")
        if not path:
            return
        if not os.path.splitext(path)[1]:
            ext_map = {'PNG image (*.png)': '.png', 'PDF document (*.pdf)': '.pdf',
                      'SVG image (*.svg)': '.svg'}
            path += ext_map.get(selected_filter, '.png')
        white_bg = self.chk_footprint_white_bg.isChecked()
        try:
            ok = self.footprint_canvas.export(path, white_bg=white_bg, dpi=200)
            if ok:
                QMessageBox.information(self, "Saved",
                                        "2D footprint saved to:\n" + path)
            else:
                QMessageBox.information(self, "Nothing to save",
                                        "Compute the envelope first.")
        except Exception as e:
            QMessageBox.warning(self, "Save error", str(e))

    def _on_pose_change(self, tid, val):
        tel = self._get_tel(tid)
        if tel is None: return
        tel['p']['pose_ha_deg']  = tel['sliders']['pose_ha_deg'].value()
        tel['p']['pose_dec_deg'] = tel['sliders']['pose_dec_deg'].value()
        self._update_alt_label(tel)
        self._draw_mount_for(tel)
        self._update_sky_markers()

    def _on_tel_param_change(self, tid, key, val):
        tel = self._get_tel(tid)
        if tel is None: return
        tel['p'][key] = val
        if key in ('pier_u', 'pier_v'):
            # Position moved: refresh this telescope's 3D mount immediately.
            self._draw_mount_for(tel)
            self._redraw_footprint_canvas()

    def _on_shed_param_change(self, key, val):
        self.p[key] = val
        if key == 'wall_angle_deg':
            # Telescope positions are defined in the shed-local frame, so
            # rotating the shed moves every telescope's world position too.
            self._draw_mount()
            self._redraw_footprint_canvas()
        if key == 'lat_deg':
            # Alt/Az of every telescope's current pose depends on latitude.
            self._update_sky_markers()

    def _on_height_adjust_changed(self, val):
        self._draw_envelope()

    def _on_fixed_height_changed(self, val):
        pass  # only takes effect on next "Compute envelope" (footprint depends on it)

    def _on_sizing_mode_changed(self, button, checked):
        if not checked:
            return
        height_first = (button is self.rb_height_first)
        self.sl_height_adjust.setEnabled(not height_first)
        self.sl_fixed_height.setEnabled(height_first)

    def _compute_envelope(self):
        if self.worker and self.worker.isRunning(): return
        for key,sl in self.sliders.items():
            self.p[key] = sl.value()
        self.p['alt_min'] = self.sl_altmin.value()

        tel_data = []
        for tel in self.telescopes:
            for key, sl in tel['sliders'].items():
                tel['p'][key] = sl.value()
            pier_xy = self._pier_world_xy(tel)
            tel_data.append((tel['id'], dict(tel['p']), pier_xy))

        sizing_mode  = 'height_first' if self.rb_height_first.isChecked() else 'footprint_first'
        fixed_height = self.sl_fixed_height.value() if sizing_mode == 'height_first' else None

        self.btn_compute.setEnabled(False)
        self.btn_compute.setText("Computing…")
        self.result_lbl.setText("Computing envelope, please wait…")
        self.worker = EnvelopeWorker(self.p, tel_data, self.horizon,
                                     sizing_mode, fixed_height)
        self.worker.finished.connect(self._on_envelope_done)
        self.worker.start()

    def _on_envelope_done(self, clouds_by_tel, poses, box):
        self.cloud_by_tel = clouds_by_tel
        self.all_poses = poses
        self.box = box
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

            if 'shed' in cfg and 'telescopes' in cfg:
                shed_cfg = cfg['shed']
                tel_cfgs = cfg['telescopes']
            else:
                # Legacy single-telescope flat config file: split the keys
                # between shed-level and telescope-level based on defaults.
                shed_cfg = {k: v for k, v in cfg.items() if k in SHED_DEFAULTS}
                tel_cfg  = {k: v for k, v in cfg.items() if k in TELESCOPE_DEFAULTS}
                tel_cfgs = [tel_cfg]

            for key, val in shed_cfg.items():
                if key == 'alt_min':
                    self.p[key] = val
                    self.sl_altmin.slider.setValue(int(val))
                elif key in self.sliders:
                    self.p[key] = val
                    sl = self.sliders[key]
                    sl.slider.setValue(int(val / sl.scale))
                else:
                    self.p[key] = val

            for tel in list(self.telescopes):
                self._remove_telescope(tel['id'], force=True)
            self.next_tel_id = 1   # so colours/ids restart cleanly on load,
                                   # matching the on-screen "Telescope 1, 2..."
                                   # order rather than continuing a stale count
            for tcfg in tel_cfgs:
                self._add_telescope(init=tcfg)

            self._draw_mount()
            for tel in self.telescopes:
                self._update_alt_label(tel)
            QMessageBox.information(self, "Config loaded",
                                    "Configuration loaded from:\n" + path)
        except Exception as e:
            QMessageBox.warning(self, "Load error", str(e))

    def _save_config(self):
        import json
        for key, sl in self.sliders.items():
            self.p[key] = sl.value()
        self.p['alt_min'] = self.sl_altmin.value()
        for tel in self.telescopes:
            for key, sl in tel['sliders'].items():
                tel['p'][key] = sl.value()

        path, _ = QFileDialog.getSaveFileName(
            self, "Save configuration", "",
            "JSON files (*.json);;All files (*)")
        if not path: return
        if not path.endswith('.json'):
            path += '.json'
        try:
            shed_keys = [k for k in self.p if not k.startswith('_')]
            cfg = dict(
                shed=  {k: self.p[k] for k in shed_keys},
                telescopes=[
                    {k: v for k, v in tel['p'].items() if not k.startswith('_')}
                    for tel in self.telescopes
                ],
            )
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
        dlg.resize(680, 640)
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
needed to house one or more German Equatorial Mount (GEM) telescopes, taking into
account the full range of valid pointing positions, the local horizon profile, and
each mount's meridian flip limit.</p>

<h2>Shed vs. Telescope parameters</h2>
<p>Parameters are split into two groups. <b>Shed</b> parameters (Site, Envelope
quality, Wall positions, Shed orientation, and the Horizon panel) are shared by the
whole site — there is only one latitude, one horizon and one building. <b>Telescope</b>
parameters live inside each telescope's own colour-coded panel and are independent
per instrument: its position, current pose, mount dimensions and tube dimensions.</p>

<h2>Telescopes</h2>
<p>Use <b>+ Add telescope</b> to add as many instruments as you like, each getting
its own coloured panel; use <b>✕ Remove</b> on a panel to delete that telescope
(at least one must remain). Every telescope's swept envelope and 3D model are drawn
in its own colour so they're easy to tell apart in the 3D view.</p>
<table>
  <tr><th>Parameter</th><th>Description</th></tr>
  <tr><td><b>U / V (mm)</b></td><td>Pier position in the shed's own local frame
      (not true compass coordinates): U runs along the shed's East-West wall
      axis, V along its North-South wall axis. If you rotate the shed's
      "Wall angle", telescopes keep their position relative to the walls.</td></tr>
  <tr><td><b>Hour angle / Declination (°)</b></td><td>Current pose of this
      telescope, shown live in the 3D view. HA: 0=meridian, +90=west, −90=east.
      Dec covers the full ±180° range to include meridian-flipped orientations.</td></tr>
</table>
<p>The status line below each telescope's pose sliders shows its current
Altitude, Azimuth, horizon limit at that azimuth, and any CW-up warning.</p>

<h2>Checking for telescope collisions</h2>
<p>There is no automatic numeric collision check between telescopes — raw
point-to-point distances between two swept envelopes are hard to interpret
meaningfully. Instead, each telescope is drawn in its own colour (both its
current 3D model and its full swept envelope point cloud); rotate and zoom
the 3D view after computing the envelope and look for coloured regions that
visually overlap. If two telescopes' clouds intersect, some combination of
their pointing positions would bring them into contact.</p>

<h2>Site</h2>
<table>
  <tr><th>Parameter</th><th>Description</th></tr>
  <tr><td><b>Latitude (°)</b></td><td>Observer latitude, shared by all
      telescopes. Affects polar axis tilt and the sky coverage calculation.</td></tr>
  <tr><td><b>Safety margin (mm)</b></td><td>Extra clearance added to all four
      walls and used as a buffer around the combined point cloud envelope.</td></tr>
</table>

<h2>Horizon profile</h2>
<p>Defines the minimum observable altitude at each azimuth, shared by all
telescopes on the site. Poses below the horizon are excluded from the
envelope calculation.</p>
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
  <tr><td><b>Export wall horizons…</b></td><td>Writes one Skychart / Cartes du
      Ciel-compatible local-horizon file per telescope — not the geographic
      horizon above, but each telescope's own shed-imposed obstruction (the
      same curves shown as dashed overlays on this chart), at the current
      wall height. Format follows the official Skychart specification
      exactly: plain text, one "azimuth altitude" pair per line in degrees
      (0°=North), '.' as decimal separator, '#'-prefixed comments allowed.
      Pick a folder; files are named <code>wall_horizon_T1.txt</code>,
      <code>wall_horizon_T2.txt</code>, etc. Requires the envelope to have
      been computed first.</td></tr>
</table>

<h2>Mount (per telescope)</h2>
<table>
  <tr><th>Parameter</th><th>Description</th></tr>
  <tr><td><b>Pier height (mm)</b></td><td>Height of the top of this pier above
      the floor. Directly sets this mount's junction height.</td></tr>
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
  <tr><td><b>HA samples</b></td><td>Number of hour angle steps in the sweep (12–72),
      shared by all telescopes. Higher = more accurate envelope but slower computation.</td></tr>
  <tr><td><b>Dec samples</b></td><td>Number of declination steps (12–48).</td></tr>
</table>

<h2>Shed sizing mode</h2>
<p>Two ways to size the shed, chosen with the radio buttons:</p>
<table>
  <tr><th>Mode</th><th>Description</th></tr>
  <tr><td><b>Footprint → Height (default)</b></td><td>The footprint (wall
      positions) comes from mechanical clearance around the swept point
      cloud plus the safety margin. The wall height is then the minimum
      needed for every valid pose, of every telescope, to have unobstructed
      sky visibility over the walls. A small <b>Adjust height (mm)</b>
      slider (±300mm) lets you nudge the computed height up or down for
      practical reasons.</td></tr>
  <tr><td><b>Height → Footprint</b></td><td>You fix the wall height yourself
      — e.g. tall enough for the mount's parking position, or a practical
      construction height — with the <b>Fixed wall height (mm)</b> slider.
      The footprint is then computed instead: each wall is pushed out only
      as far as needed so that, at exactly this height, no valid pose's
      sightline is obstructed. A wall is never allowed closer than plain
      mechanical clearance requires, even if the fixed height would
      technically allow it. A taller fixed height requires a larger
      footprint (a low-altitude sightline needs more horizontal room to
      climb above a taller wall); a fixed height at or below the naturally
      computed minimum needs no more room than mechanical clearance alone.</td></tr>
</table>
<p>Switch modes, then press <b>Compute envelope</b> again — the mode is
read at that point, not applied retroactively to the last result.</p>

<h2>Wall positions</h2>
<p>Extra offset (mm) added to each wall beyond the computed combined envelope
+ safety margin. Useful to model a real building where one wall may be
further away than the minimum. The wall height is then recalculated for the
actual wall position.</p>

<h2>Shed orientation</h2>
<p><b>Wall angle (°)</b> — orientation of the shed's rectangular footprint
relative to true North/East, clockwise-positive. At 0° the walls run exactly
N-S/E-W. A non-zero angle rotates the shed's four walls around the site while
each mount geometry itself stays correctly polar-aligned (a real polar axis
must always point at the true pole, regardless of how the shed is built).
Telescope positions (U/V) are defined relative to these walls, so they move
together with the shed when this angle changes.</p>

<h2>Wall height calculation</h2>
<p>For each valid pose of every telescope, its tube is extended to 20 m along
its optical axis. The intersection of this extended cylinder with each wall
plane forms an ellipse. The <b>minimum Z</b> of all ellipse intersection
points across all poses of all telescopes gives the required wall height —
the lowest point through which the sky must remain visible for every
instrument.</p>

<h2>Configuration</h2>
<p><b>⬆ Load config</b> / <b>⬇ Save config</b> — save and restore the shed
parameters and the full list of telescopes (except the horizon profile) as a
JSON file. Older single-telescope configuration files are still readable and
are imported as one telescope.</p>

<h2>3D view navigation</h2>
<table>
  <tr><td><b>Left drag</b></td><td>Rotate</td></tr>
  <tr><td><b>Right drag / scroll</b></td><td>Zoom</td></tr>
  <tr><td><b>Middle drag</b></td><td>Pan</td></tr>
</table>

<h2>2D Footprint tab</h2>
<p>A locked, top-down (bird's-eye) view of the shed footprint alongside the
3D view — easier to read exact positions and distances from than orbiting
the 3D camera to look straight down. Shows the wall rectangle, each
telescope's pier (coloured dot) and a faint top-down shadow of its swept
envelope, and a small orange compass arrow pointing to true North.</p>
<table>
  <tr><th>Reference frame</th><th>Description</th></tr>
  <tr><td><b>True N/E (compass)</b></td><td>Grid axes are true East/North.
      The shed rectangle is drawn rotated whenever the "Wall angle" is
      non-zero, matching its real compass orientation.</td></tr>
  <tr><td><b>Wall-aligned (shed-local)</b></td><td>Grid axes are the shed's
      own U/V directions. The shed rectangle is always drawn axis-aligned,
      regardless of "Wall angle"; the compass arrow rotates instead to show
      where true North actually points.</td></tr>
</table>
<p>Both modes use a plain, axes-aligned grid — only the shed's drawn
orientation (and the compass arrow) changes between the two.</p>

<h2>3D model export (STL)</h2>
<p>Exports a 3D-printable model — the telescope mounts at their current
poses, plus solid shed walls and a floor slab — from the "Export 3D model
(STL)…" button above the 3D view. Unlike the on-screen 3D view, the walls
are exported as actual solid panels (not just wireframe edges), sized to
the exact footprint and current wall height. Swept-envelope point clouds
are never included; STL is a solid-surface format and points aren't
meaningful geometry to it.</p>
<table>
  <tr><th>Control</th><th>Description</th></tr>
  <tr><td><b>Scale 1:N</b></td><td>The shed is real-world sized (metres);
      this divides every dimension by N before saving so the result fits a
      normal print bed. E.g. a 4.5 m shed at 1:20 becomes ~225 mm.</td></tr>
  <tr><td><b>Wall/floor thickness (mm, model scale)</b></td><td>How thick the
      exported wall and floor panels should be, specified in the
      <i>printed</i> model's own millimetres (after scaling) — not the
      real-world shed's wall thickness.</td></tr>
</table>
<p>The exported file merges every part (walls, floor, every telescope's
pier/arms/tube/counterweight) into a single STL. Parts aren't fused into
one watertight body — they're just positioned correctly relative to each
other — which is normal for a multi-part STL and something slicers handle
fine, though you may want to run it through your slicer's mesh-repair pass
first if your software is picky about strict manifold geometry.</p>
<p>Each telescope's <b>RA axis diameter</b> and <b>DEC axis diameter</b>
(in the Mount section) directly control how thick those rods print — worth
increasing from the defaults if thin axle rods break or warp when printed.</p>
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
