# -*- coding: utf-8 -*-
"""echo2d_wake — DLW 介质管尾场的 ECHO2D 数值模拟驱动 + 缓存 + 束流应用.

把 notebook 里"解析 Ng 理论产生能量啁啾"的路径替换为 ECHO2D 数值尾场:

    P_wake, echo_diag = echo2d_wake.get_echo2d_wake(P_after_B)

物理链条
--------
1. 从 ParticleGroup 取纵向线密度 λ(u)(u = z_max - z,束头 u=0,向尾递增,
   与 ECHO2D 剖面文件"从头到尾"的约定一致)。
2. 在缓存 `echo2d_runs/` 里找已完成的 ECHO2D 跑;匹配判据是**物理的**:
   用快速 Ng 解析格林函数分别对(缓存剖面 / 当前剖面)卷积并在当前束流上拟合
   核心啁啾 h,|h_cur/h_cached - 1| <= tol_h 才算命中。(实测:corr≈0.89 的
   剖面差异会造成 ~19% 的 h 偏差,而 Ng vs ECHO2D 在同剖面同几何下只差 ~3%,
   所以 Ng 比值是可靠的相似性度量;真正加载到束流上的永远是 ECHO2D 数值结果。)
3. 未命中则自动在后台启动一个新的 ECHO2D 跑(本机单核约 30+ 小时),同时按
   `on_miss` 策略处理当前调用(默认:用最近的已完成缓存 + 打印醒目警告)。
4. 将 wakeL_00.txt(单位 V/nC,轴对称 m=0 模)插值到粒子:
       ΔE(u)[eV] = Q[nC] * W(u)[V/nC],   δ = ΔE / (γ0 · m_e c²)
   只改能量行,z/横向不变。此数学与 2026-06 在
   `...copy 3.ipynb` Step 7b 中对照解析尾场验证过(总能损一致 0.2%)。

ECHO2D 侧的输入输出约定(v3.5 手册 §4.3)
-----------------------------------------
- 剖面文件: 首行注释,两列 `s[m]  charge[任意单位]`,s 均匀步长、从束头递增;
- input_in.txt: 幾何/网格模板取自用户验证过的 Echo_2D/input_in.txt
  (StepZ=StepY=0.1 µm,窗口 MeshLength×StepZ,铜壁+介质层几何,Offset=1);
- 输出: `round/wakeL_00.txt`,6 行表头 + 两列 `s[m]  W(s)[V/nC]`(圆几何 m=0)。
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import optimize, signal, special, stats

# 与 notebook 完全一致的 data 模块解析(顶层 `import data`,来自 ~/lattice_tool)
_LATTICE_TOOL_DIR = '/home/xiongjk/lattice_tool'
try:
    import data as _lt_data
except ImportError:                                            # pragma: no cover
    if _LATTICE_TOOL_DIR not in sys.path:
        sys.path.append(_LATTICE_TOOL_DIR)
    import data as _lt_data

# --------------------------------------------------------------------------
# 路径与常数
# --------------------------------------------------------------------------
WORK_DIR = Path(__file__).resolve().parent                    # .../ADM+WAKE
ECHO2D_TEMPLATE_DIR = WORK_DIR / 'Echo_2D'
DEFAULT_GEOMETRY_FILE = ECHO2D_TEMPLATE_DIR / 'ultrafast_node01_slim.txt'
DEFAULT_RUNS_ROOT = WORK_DIR / 'echo2d_runs'
ECHO2D_BIN = WORK_DIR.parent / 'bin' / 'echo2d'
MEC2_EV = 510998.95
_K_E = 8.987_551_7923e9                                       # 1/(4πε0)

# 网格参数 = 用户验证过的 Echo_2D/input_in.txt 取值
DEFAULT_MESH = {
    'step_z_m': 1.0e-7,
    'step_y_m': 1.0e-7,
    'mesh_length': 50,        # 移动窗口长度(格数);窗口 = mesh_length*step_z
    'n_steps_in_conductive': 10,
    'offset': 1,              # 铅笔束径向位置(格数): r0=(offset+0.5)*step_y
}

_INPUT_TEMPLATE = """%%%%%%%%%%%%%% geometry %%%%%%%%%%%%%%%%%%%%

GeometryFile={geometry_name}
Units=mm\t% -m/cm/mm
GeometryType=round\t % recta / round
Width=0.08\t% in meters
SymmetryCondition=magn\t % magn/elec
Convex=1

%%%%%%%%%%%%%% beam %%%%%%%%%%%%%%%%%%%%%%%%

InPartFile={profile_name}
BunchSigma=-
Offset={offset}
InjectionTimeStep=0

%%%%%%%%%%%%%%  field %%%%%%%%%%%%%%%%%%%%%%

InFieldDir=-
PortDir=-
PortPosition=-1

%%%%%%%%%%%%%% model %%%%%%%%%%%%%%%%%%%%%%%

WakeIntMethod=dir
Modes={modes}
ParticleMotion=0
ParticleField=1
CurrentFilter=0
ParticleLoss=0

%%%%%%%%%%%%%% mesh %%%%%%%%%%%%%%%%%%%%%%%

MeshLength={mesh_length}
StartPosition=0
TimeSteps={time_steps}
StepY={step_y}
StepZ={step_z}
NStepsInConductive={n_cond}
AdjustMesh=0
MeshMotionFile=-

%%%%%%%%%%%%%% monitors %%%%%%%%%%%%%%%%%%%%%%%
{wake_monitor_line}
DumpField=0
DumpParticles=0
DumpCurrent=0
DumpMesh=0
"""


# --------------------------------------------------------------------------
# 束流剖面
# --------------------------------------------------------------------------
def bunch_profile_from_pg(P, n_bins=110, pad_frac=0.02):
    """从 ParticleGroup 取归一化线密度剖面(ECHO2D 剖面文件约定).

    返回 dict: s_m(从束头递增, 均匀步长), rho(max=1), span_m, sigma_z_m 等。
    """
    z = np.asarray(P.z, dtype=float)
    w = np.asarray(P.weight, dtype=float)
    u = float(np.max(z)) - z
    span = float(np.max(u)) * (1.0 + float(pad_frac))
    edges = np.linspace(0.0, span, int(n_bins) + 1)
    cnt, _ = np.histogram(u, bins=edges, weights=w)
    s = 0.5 * (edges[:-1] + edges[1:])
    peak = float(np.max(cnt))
    if peak <= 0:
        raise RuntimeError('echo2d_wake: 空线密度')
    return {
        's_m': s,
        'rho': cnt / peak,
        'span_m': span,
        'sigma_z_m': float(np.std(z)),
        'n_macro': int(z.size),
        'charge_C': abs(float(P.charge)),
    }


def profile_from_file(path):
    """读剖面文件(兼容带/不带 % 注释首行,如 UED_c.txt)。"""
    arr = np.loadtxt(path, comments='%')
    return {'s_m': arr[:, 0], 'rho': arr[:, 1] / max(float(np.max(arr[:, 1])), 1e-300),
            'span_m': float(arr[-1, 0]), 'sigma_z_m': None, 'n_macro': None, 'charge_C': None}


def write_profile_file(path, profile):
    s, rho = np.asarray(profile['s_m'], float), np.asarray(profile['rho'], float)
    lines = ['%  s[m]  \t charge [normalized]']
    lines += [f'{si:.7e}\t {ri:.7e}' for si, ri in zip(s, rho)]
    Path(path).write_text('\n'.join(lines) + '\n')


def profile_key(profile, geometry_file, mesh):
    """内容哈希(精确重复检测;宽容匹配交给 Ng h-gate)。

    用与 write_profile_file 相同的 %.7e 文本形式做哈希,保证
    内存 profile → 写盘 → 读回 的 key 严格一致(%.7e 往返稳定)。
    """
    h = hashlib.sha1()
    h.update(Path(geometry_file).read_bytes())
    h.update(json.dumps(mesh, sort_keys=True).encode())
    s = np.asarray(profile['s_m'], float)
    r = np.asarray(profile['rho'], float)
    r = r / max(float(np.max(r)), 1e-300)
    h.update('\n'.join(f'{si:.7e} {ri:.7e}' for si, ri in zip(s, r)).encode())
    return h.hexdigest()[:10]


# --------------------------------------------------------------------------
# Ng 解析格林函数 —— 只作缓存匹配的"h 相似性度量",不进入物理结果
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class NgGeom:
    eps_r: float
    a_outer_m: float      # 金属壁半径(介质外缘)
    b_inner_m: float      # 真空孔半径(介质内缘)
    length_m: float

    @property
    def xi(self):
        return self.b_inner_m / self.a_outer_m


def parse_geometry(geometry_file=DEFAULT_GEOMETRY_FILE, units='mm'):
    """从 ECHO2D 几何文件解析 (ε_r, b, a, L)——几何的单一事实来源。

    文件格式(手册 §4.3.1): 材料行 `n eps mu cond`,段行 `z0 r0 z1 r1 ...`。
    介质层的径向范围 {r_min,r_max} → (b,a),纵向最大 z → L。
    """
    scale = {'m': 1.0, 'cm': 1e-2, 'mm': 1e-3}[units]
    rows = []
    for ln in Path(geometry_file).read_text().splitlines():
        ln = ln.strip()
        if not ln or ln.startswith('%'):
            continue
        rows.append([float(t) for t in ln.split()])
    # 第一有效行 = 材料总数;其后每块: 头行 (n_seg, eps, mu, cond) + n_seg 段行
    idx = 1
    diel = None
    while idx < len(rows):
        head = rows[idx]
        n_seg = int(head[0])
        eps = float(head[1]) if len(head) >= 2 else 1.0
        segs = rows[idx + 1: idx + 1 + n_seg]
        if eps > 1.0 and diel is None:
            diel = (eps, segs)
        idx += 1 + n_seg
    if diel is None:
        raise RuntimeError(f'echo2d_wake: {geometry_file} 中未找到介质 (eps>1) 材料块')
    eps, segs = diel
    radii = sorted({round(v, 12) for seg in segs for v in (seg[1], seg[3])})
    zmax = max(v for seg in segs for v in (seg[0], seg[2]))
    return NgGeom(eps_r=eps, a_outer_m=radii[-1] * scale,
                  b_inner_m=radii[0] * scale, length_m=zmax * scale)


def _ng_D0(x, g):
    xi = g.xi
    p0 = special.jv(0, x) * special.yv(0, xi * x) - special.yv(0, x) * special.jv(0, xi * x)
    p0p = special.jv(0, x) * special.yvp(0, xi * x, 1) - special.yv(0, x) * special.jvp(0, xi * x, 1)
    return x * p0p + (x * x * xi / (2.0 * g.eps_r)) * p0


_NG_MODE_CACHE = {}


def ng_modes(g, n_modes=10, x_max=260.0, n_scan=500_000):
    key = (round(g.eps_r, 12), round(g.a_outer_m, 15), round(g.b_inner_m, 15), n_modes)
    if key in _NG_MODE_CACHE:
        return _NG_MODE_CACHE[key]
    xs = np.linspace(1e-6, x_max, n_scan)
    ys = _ng_D0(xs, g)
    roots = []
    for i in range(1, len(xs)):
        y0, y1 = ys[i - 1], ys[i]
        if not (np.isfinite(y0) and np.isfinite(y1)):
            continue
        if y0 == 0.0 or y0 * y1 < 0.0:
            try:
                r = optimize.brentq(lambda xx: _ng_D0(xx, g), xs[i - 1], xs[i], xtol=1e-13, rtol=1e-13)
            except ValueError:
                continue
            if not roots or abs(r - roots[-1]) > 1e-4:
                roots.append(float(r))
                if len(roots) >= n_modes:
                    break
    x = np.asarray(roots)
    if x.size < n_modes:
        raise RuntimeError('echo2d_wake: Ng 模式根不足')
    h = 1e-6 * np.maximum(1.0, np.abs(x))
    Dp = (_ng_D0(x + h, g) - _ng_D0(x - h, g)) / (2 * h)
    p0 = special.jv(0, x) * special.yv(0, g.xi * x) - special.yv(0, x) * special.jv(0, g.xi * x)
    Fhat = (4.0 / (g.eps_r * g.xi)) * x * p0 / Dp
    k = x / (g.a_outer_m * np.sqrt(g.eps_r - 1.0))
    A = _K_E / (g.a_outer_m ** 2) * Fhat
    _NG_MODE_CACHE[key] = (k, A)
    return k, A


def ng_bunch_wake(profile, geom, n_grid=8192):
    """Ng 点尾场与剖面的因果卷积 → (u 网格, 减速电压 V·C⁻¹×L,即每库仑)."""
    s_p = np.asarray(profile['s_m'], float)
    rho_p = np.asarray(profile['rho'], float)
    span = float(s_p[-1])
    du = span / n_grid
    ug = np.arange(n_grid) * du
    lam = np.interp(ug, s_p, rho_p, left=0.0, right=0.0)
    tot = float(lam.sum() * du)
    if tot <= 0:
        raise RuntimeError('echo2d_wake: 剖面为空')
    lam = lam / tot
    k, A = ng_modes(geom)
    w_pt = np.sum(A[:, None] * np.cos(k[:, None] * ug[None, :]), axis=0)
    conv = signal.fftconvolve(lam, w_pt, mode='full')[:n_grid] * du
    conv = conv - 0.5 * lam * w_pt[0] * du                       # 束载荷基本定理: 自作用取一半
    return ug, -conv * geom.length_m


def ng_core_h(profile, geom, z_ref, q_C, E0_eV, nsigma=1.5):
    """把 Ng 卷积尾场加载到参考束 z 上拟合核心啁啾 h(仅作相似性度量)."""
    ug, Vdec = ng_bunch_wake(profile, geom)
    u = float(np.max(z_ref)) - np.asarray(z_ref, float)
    dgg = np.interp(u, ug, Vdec, left=0.0, right=float(Vdec[-1])) * q_C / E0_eV
    z0 = z_ref - np.mean(z_ref)
    m = np.abs(z0) <= nsigma * np.std(z0)
    slope, _, r, _, _ = stats.linregress(np.asarray(z_ref, float)[m], dgg[m])
    return float(slope), float(r ** 2)


# --------------------------------------------------------------------------
# ECHO2D run 管理
# --------------------------------------------------------------------------
def write_run_inputs(run_dir, profile, geometry_file=DEFAULT_GEOMETRY_FILE,
                     mesh=None, modes=(0,), time_steps=-1,
                     wake_monitor=(50_000, 4_000_000, 50_000), note=''):
    """在 run_dir 写全部 ECHO2D 输入(剖面、几何快照、input_in.txt、meta.json)。"""
    mesh = dict(DEFAULT_MESH, **(mesh or {}))
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    window = mesh['mesh_length'] * mesh['step_z_m']
    span = float(np.asarray(profile['s_m'], float)[-1])
    if span > 0.95 * window:                                    # 束长超窗则自动扩窗
        mesh['mesh_length'] = int(np.ceil(span * 1.8 / mesh['step_z_m'] / 10.0) * 10)
    write_profile_file(run_dir / 'profile.txt', profile)
    geom_dst = run_dir / Path(geometry_file).name
    shutil.copyfile(geometry_file, geom_dst)
    wm = ('WakeMonitor=%d \t%d \t%d ' % tuple(wake_monitor)) if wake_monitor else ''
    (run_dir / 'input_in.txt').write_text(_INPUT_TEMPLATE.format(
        geometry_name=geom_dst.name, profile_name='profile.txt',
        offset=mesh['offset'], modes=' '.join(str(m) for m in modes),
        mesh_length=mesh['mesh_length'], time_steps=time_steps,
        step_y=f"{mesh['step_y_m']:g}", step_z=f"{mesh['step_z_m']:g}",
        n_cond=mesh['n_steps_in_conductive'], wake_monitor_line=wm))
    meta = {
        'created_utc': _dt.datetime.utcnow().isoformat() + 'Z',
        'key': profile_key(profile, geometry_file, mesh),
        'geometry_file': str(geometry_file),
        'geometry_sha1': hashlib.sha1(Path(geometry_file).read_bytes()).hexdigest()[:12],
        'mesh': mesh, 'modes': list(modes), 'time_steps': time_steps,
        'profile_span_m': span,
        'profile_sigma_z_m': profile.get('sigma_z_m'),
        'profile_n_macro': profile.get('n_macro'),
        'note': note,
    }
    (run_dir / 'meta.json').write_text(json.dumps(meta, indent=2))
    return meta


def launch_run(run_dir, echo2d_bin=None):
    """后台(setsid)启动 ECHO2D;立即返回 pid。日志 → run_dir/log.txt。"""
    run_dir = Path(run_dir)
    exe = Path(echo2d_bin or ECHO2D_BIN)
    if not exe.exists():
        raise FileNotFoundError(f'echo2d 可执行文件不存在: {exe}')
    log = open(run_dir / 'log.txt', 'w')
    proc = subprocess.Popen([str(exe)], cwd=str(run_dir), stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True)
    meta = json.loads((run_dir / 'meta.json').read_text())
    meta['pid'] = proc.pid
    meta['launched_utc'] = _dt.datetime.utcnow().isoformat() + 'Z'
    (run_dir / 'meta.json').write_text(json.dumps(meta, indent=2))
    return proc.pid


def run_state(run_dir):
    """→ {'state': done|running|dead|missing, 'percent': int|None}"""
    run_dir = Path(run_dir)
    wake = run_dir / 'round' / 'wakeL_00.txt'
    meta = {}
    mp = run_dir / 'meta.json'
    if mp.exists():
        meta = json.loads(mp.read_text())
    log = run_dir / 'log.txt'
    tail = log.read_text()[-4000:] if log.exists() else ''
    if meta.get('imported') or 'Ready!' in tail:
        if wake.exists():
            return {'state': 'done', 'percent': 100}
    pid = meta.get('pid')
    if pid:
        try:
            os.kill(int(pid), 0)
            alive = True
        except (OSError, ProcessLookupError):
            alive = False
        pct = None
        m = re.findall(r'mode\s+\d+:\s+(\d+)%', tail)
        if m:
            pct = int(m[-1])
        return {'state': 'running' if alive else 'dead', 'percent': pct}
    return {'state': 'missing' if not wake.exists() else 'done',
            'percent': 100 if wake.exists() else None}


def read_wake_file(path):
    """读 wakeL_XX.txt → (s[m], W[V/nC])。兼容 6 行表头原始格式与去表头纯数据。"""
    lines = Path(path).read_text().splitlines()
    last_comment = -1
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith('%'):
            last_comment = i
    rows = []
    for ln in lines[last_comment + 1:]:
        t = ln.split()
        if len(t) >= 2:
            try:
                rows.append((float(t[0]), float(t[1])))
            except ValueError:
                continue
    arr = np.asarray(rows, float)
    if arr.size == 0 or np.any(np.diff(arr[:, 0]) <= 0):
        raise RuntimeError(f'echo2d_wake: 无法解析尾场文件 {path}')
    return arr[:, 0], arr[:, 1]


def list_runs(runs_root=DEFAULT_RUNS_ROOT):
    out = []
    root = Path(runs_root)
    if not root.exists():
        return out
    for d in sorted(root.iterdir()):
        if not d.is_dir() or not (d / 'profile.txt').exists():
            continue
        out.append({'run_dir': d, 'state': run_state(d),
                    'meta': (json.loads((d / 'meta.json').read_text())
                             if (d / 'meta.json').exists() else {}),
                    'profile': profile_from_file(d / 'profile.txt')})
    return out


# --------------------------------------------------------------------------
# 尾场 → 束流(与 copy3 Step 7b 验证过的数学一致)
# --------------------------------------------------------------------------
def apply_wake_to_pg(P_in, s_wake, W_V_per_nC, mass_eV=MEC2_EV):
    z = np.asarray(P_in.z, dtype=float)
    gamma0 = float(np.mean(P_in.gamma))
    delta0 = (np.asarray(P_in.gamma, float) - gamma0) / gamma0
    mat = np.vstack((P_in.x, P_in.xp, P_in.y, P_in.yp, P_in.z, delta0)).astype(float)
    E0_eV = gamma0 * mass_eV
    u = float(np.max(z)) - z
    Q_nC = abs(float(P_in.charge)) / 1e-9
    delta_wake = (Q_nC * np.interp(u, s_wake, W_V_per_nC,
                                   left=0.0, right=float(W_V_per_nC[-1]))) / E0_eV
    mat[5, :] = mat[5, :] + delta_wake
    P_out = _lt_data.matrix_to_pg(mat, e_charge=float(P_in.charge), mean_gamma=gamma0)
    order = np.argsort(u)
    diag = {
        'E0_eV': E0_eV, 'gamma0': gamma0, 'charge_C': abs(float(P_in.charge)),
        'DeltaE_eV_min': float(np.min(delta_wake)) * E0_eV,
        'DeltaE_eV_max': float(np.max(delta_wake)) * E0_eV,
        'delta_wake_min': float(np.min(delta_wake)),
        'delta_wake_max': float(np.max(delta_wake)),
        'u_grid_m': np.asarray(s_wake, float),
        'delta_wake_grid': (Q_nC * np.asarray(W_V_per_nC, float)) / E0_eV,
        'u_span_m': float(np.max(u)),
        '_u_sorted': u[order][:: max(1, len(order) // 512)],
    }
    return P_out, diag


# --------------------------------------------------------------------------
# 编排器
# --------------------------------------------------------------------------
def get_echo2d_wake(P_in, *, tol_h=0.02, on_miss='launch-nearest', force_new=False,
                    runs_root=DEFAULT_RUNS_ROOT, geometry_file=DEFAULT_GEOMETRY_FILE,
                    mesh=None, n_bins=110, verbose=True):
    """主入口:返回 (P_wake, diag)。

    on_miss: 'launch-nearest' 未命中→启动新跑 + 先用最近缓存(带醒目警告)
             'launch-error'   未命中→启动新跑 + 抛异常(等跑完再重跑 cell)
             'nearest'        未命中→只用最近缓存,不启动
             'error'          未命中→只抛异常
    """
    mesh_eff = dict(DEFAULT_MESH, **(mesh or {}))
    prof = bunch_profile_from_pg(P_in, n_bins=n_bins)
    geom = parse_geometry(geometry_file)
    q_C = abs(float(P_in.charge))
    gamma0 = float(np.mean(P_in.gamma))
    E0_eV = gamma0 * MEC2_EV
    z_ref = np.asarray(P_in.z, float)
    h_cur_pred, _ = ng_core_h(prof, geom, z_ref, q_C, E0_eV)
    key = profile_key(prof, geometry_file, mesh_eff)

    cands, running = [], []
    for rec in list_runs(runs_root):
        st = rec['state']['state']
        try:
            h_pred, _ = ng_core_h(rec['profile'], geom, z_ref, q_C, E0_eV)
        except Exception:
            continue
        ratio = h_cur_pred / h_pred if h_pred else np.inf
        entry = {'run_dir': rec['run_dir'], 'meta': rec['meta'],
                 'state': rec['state'], 'h_pred_cached': h_pred, 'h_ratio': ratio,
                 'exact': rec['meta'].get('key') == key}
        (cands if st == 'done' else running if st == 'running' else []).append(entry)

    def _dev(e):
        return abs(e['h_ratio'] - 1.0)

    best = min(cands, key=_dev) if cands else None
    hit = (best is not None) and (best['exact'] or _dev(best) <= tol_h) and not force_new

    launched = None
    if not hit:
        same_pending = [r for r in running if r['exact'] or _dev(r) <= tol_h]
        if on_miss.startswith('launch') and not same_pending:
            run_dir = Path(runs_root) / (
                _dt.datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + key)
            write_run_inputs(run_dir, prof, geometry_file=geometry_file, mesh=mesh_eff,
                             note='auto-launched by get_echo2d_wake (profile miss)')
            pid = launch_run(run_dir)
            launched = str(run_dir)
            if verbose:
                print(f'[echo2d] 已后台启动新 ECHO2D 跑 (pid={pid}, 本机约 30+ 小时):\n'
                      f'         {run_dir}\n'
                      f'         进度: tail -f {run_dir}/log.txt ;跑完后重新执行本 cell 即命中缓存')
        elif same_pending and verbose:
            sp = same_pending[0]
            pct = sp['state']['percent']
            print(f"[echo2d] 匹配的 ECHO2D 跑正在进行 ({pct if pct is not None else '<1'}%): {sp['run_dir']}")
        if on_miss.endswith('error') or best is None:
            raise RuntimeError(
                'echo2d_wake: 缓存中没有可用的 ECHO2D 尾场'
                + (f'(最近缓存的预计 h 偏差 {abs(best["h_ratio"]-1)*100:.1f}% 超出 tol {tol_h*100:.0f}%)' if best else '(缓存为空)')
                + (f';新跑已启动: {launched}' if launched else '')
                + (f";进行中: {[str(r['run_dir']) for r in running]}" if running else ''))

    s_w, W_w = read_wake_file(Path(best['run_dir']) / 'round' / 'wakeL_00.txt')
    P_out, diag = apply_wake_to_pg(P_in, s_w, W_w)
    stale = not (best['exact'] or _dev(best) <= tol_h)
    diag.update({
        'model': 'echo2d',
        'run_dir': str(best['run_dir']),
        'wake_file': str(Path(best['run_dir']) / 'round' / 'wakeL_00.txt'),
        'imported_seed': bool(best['meta'].get('imported', False)),
        'geometry': {'eps_r': geom.eps_r, 'a_outer_m': geom.a_outer_m,
                     'b_inner_m': geom.b_inner_m, 'length_m': geom.length_m},
        'gate': {'h_pred_current': h_cur_pred, 'h_pred_cached': best['h_pred_cached'],
                 'h_ratio_cur_over_cached': best['h_ratio'], 'tol_h': tol_h,
                 'exact_key_match': bool(best['exact'])},
        'stale': stale,
        'launched_run_dir': launched,
        'profile_key': key,
    })
    if verbose:
        tag = '精确命中' if best['exact'] else ('容差命中' if not stale else '!! 陈旧缓存 !!')
        print(f"[echo2d] 尾场来源: {best['run_dir']}  [{tag}]")
        print(f"[echo2d]   Ng-gate: h_pred(当前束)={h_cur_pred:.1f}/m, "
              f"h_pred(缓存剖面)={best['h_pred_cached']:.1f}/m, 比值={best['h_ratio']:.4f} (tol ±{tol_h*100:.0f}%)")
        if stale:
            print(f"[echo2d]   *** 警告: 缓存剖面与当前束流失配,h 预计偏差 "
                  f"{abs(best['h_ratio']-1)*100:.1f}%;结果仅作近似,等新跑完成后重跑本 cell ***")
    return P_out, diag


def provenance_dict(diag):
    """diag 的 JSON 安全子集(写入 dba_impactz_params.json 的 'wake' 块)。"""
    keep = ('model', 'run_dir', 'wake_file', 'imported_seed', 'geometry', 'gate',
            'stale', 'launched_run_dir', 'profile_key', 'E0_eV', 'gamma0', 'charge_C',
            'DeltaE_eV_min', 'DeltaE_eV_max', 'delta_wake_min', 'delta_wake_max')
    return {k: diag[k] for k in keep if k in diag}


def import_external_run(src_wake_file, src_profile_file, runs_root=DEFAULT_RUNS_ROOT,
                        geometry_file=DEFAULT_GEOMETRY_FILE, mesh=None, note=''):
    """把外部完成的 ECHO2D 结果(尾场+剖面)导入缓存,作为种子。"""
    mesh = dict(DEFAULT_MESH, **(mesh or {}))
    prof = profile_from_file(src_profile_file)
    key = profile_key(prof, geometry_file, mesh)
    run_dir = Path(runs_root) / ('seed_' + Path(src_profile_file).stem + '_' + key)
    (run_dir / 'round').mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src_profile_file, run_dir / 'profile.txt')
    shutil.copyfile(geometry_file, run_dir / Path(geometry_file).name)
    shutil.copyfile(src_wake_file, run_dir / 'round' / 'wakeL_00.txt')
    meta = {
        'created_utc': _dt.datetime.utcnow().isoformat() + 'Z',
        'key': key, 'imported': True, 'note': note or f'imported from {src_wake_file}',
        'geometry_file': str(geometry_file),
        'geometry_sha1': hashlib.sha1(Path(geometry_file).read_bytes()).hexdigest()[:12],
        'mesh': mesh, 'modes': [0],
        'source_wake_file': str(src_wake_file),
        'source_profile_file': str(src_profile_file),
    }
    (run_dir / 'meta.json').write_text(json.dumps(meta, indent=2))
    return run_dir
