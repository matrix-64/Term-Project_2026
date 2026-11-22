import os
import json
import numpy as np
from tqdm import tqdm

os.chdir(os.path.dirname(os.path.abspath(__file__)))

with open('config.json', 'r', encoding='utf-8') as f:
    config = json.load(f)

p = config['physics']
v = config.get('visual', {})

t_max = config['t_max']
num_steps = config.get('total_frames', 120)
EXACT_PARTICLES = config.get('target_particles', 35000)

# 구조별 입자 정밀 할당 (총 35,000개)
N_bulge = 6000      # 중심 막대 & 팽대부
N_base_disk = 9000  # 은하 바탕 원반
N_major = 12000     # 2대 주나선팔
N_minor = 6000      # 2대 부나선팔
N_orion = 2000      # 오리온 가지

xy_lim = p['xy_lim']
z_lim = p['z_lim']
xy_lim_ext = p.get('xy_lim_ext', 6.5)
z_lim_ext = p.get('z_lim_ext', 6.5)

# 물리학 상수
Rd = p['Rd']
z0 = p['z0']
R_flare = p['R_flare']

w_0 = p['w_0']
w_p = p.get('w_p', 0.33)
w_sun = w_p

dR_sun = p.get('dR_sun', 0.04)
kappa_sun = p.get('kappa_sun', 0.578)
A_z_sun = p.get('A_z_sun', 0.008)
nu_z_sun = p.get('nu_z_sun', 1.20)

R_bar = p['R_bar']
q_bar = p['q_bar']
b_bar = q_bar * R_bar

A_w1 = p['A_w1']
A_w2 = p['A_w2']
w_p1 = p['w_p1']
w_p2 = p['w_p2']

pitch_rad = np.radians(p.get('pitch_deg', 12.5))
D = 1.0 / np.tan(pitch_rad)

sigma_major = 0.14
sigma_minor = 0.12

R_sun = p.get('R_sun', 0.818)
phi_bar_rad = np.radians(p.get('phi_bar_deg', 28.0))

phase_spiral_sun = D * np.log(1.0 + R_sun / R_bar)
theta_sun_0 = (phi_bar_rad + phase_spiral_sun + 0.35) % (2 * np.pi)

phi_R = 0.8
phi_z = np.arcsin(0.002 / A_z_sun)

lmc_0 = np.array([-0.10, -4.10, -2.70])
smc_0 = np.array([1.60, -3.80, -4.40])
w_lmc = p.get('w_lmc', 0.025)

def generate_frame_particles(t, seed=42):
    np.random.seed(seed)

    theta_bar = theta_sun_0 + phi_bar_rad + w_0 * t
    theta_spiral = theta_sun_0 + phi_bar_rad + w_p * t

    R_sun_t = R_sun + dR_sun * np.cos(kappa_sun * t + phi_R)
    d_theta_sun = (2.0 * w_sun / kappa_sun) * (dR_sun / R_sun) * np.sin(kappa_sun * t + phi_R)
    theta_sun_t = theta_sun_0 + w_sun * t + d_theta_sun

    x_sun = R_sun_t * np.cos(theta_sun_t)
    y_sun = R_sun_t * np.sin(theta_sun_t)
    z_sun = A_z_sun * np.sin(nu_z_sun * t + phi_z)

    # [1] 중심 팽대부 & 막대 (Bulge/Bar)
    r_b = np.random.exponential(scale=0.10, size=N_bulge)
    r_b = np.clip(r_b, 0, 0.35)
    phi_b = np.random.uniform(0, 2 * np.pi, size=N_bulge)
    z_b = np.random.normal(0, 0.035, size=N_bulge)

    xb_flat = r_b * np.cos(phi_b) * (R_bar / 0.30)
    yb_flat = r_b * np.sin(phi_b) * (b_bar / 0.30)

    x_b = xb_flat * np.cos(theta_bar) - yb_flat * np.sin(theta_bar)
    y_b = xb_flat * np.sin(theta_bar) + yb_flat * np.cos(theta_bar)

    # [2] 은하 바탕 원반 (Base Disk)
    u_base = np.random.uniform(0, 0.99, size=N_base_disk)
    r_base = -Rd * np.log(1.0 - u_base)
    r_base = np.clip(r_base, 0.02, 2.0)
    phi_base = np.random.uniform(0, 2 * np.pi, size=N_base_disk)
    x_base = r_base * np.cos(phi_base)
    y_base = r_base * np.sin(phi_base)

    zeta_base = np.random.logistic(loc=0, scale=0.25, size=N_base_disk)
    z_base = zeta_base * z0 * (1.0 + 0.15 * np.exp(r_base / R_flare))

    # [3] 2대 주나선팔 (Major Arms) - 💥 [경계링 제거] R=0부터 연속 생성
    r_maj = np.random.gamma(shape=2.2, scale=0.35, size=N_major)
    r_maj = np.clip(r_maj, 0.02, 2.1)
    phase_maj = D * np.log(1.0 + r_maj / R_bar)
    arm_choice_maj = np.random.choice([0.0, np.pi], size=N_major)
    dtheta_maj = np.random.normal(0, sigma_major, size=N_major)
    phi_maj = theta_spiral + phase_maj + arm_choice_maj + dtheta_maj

    x_maj = r_maj * np.cos(phi_maj)
    y_maj = r_maj * np.sin(phi_maj)

    u_norm_maj = r_maj / 2.2
    S_arm_maj = 1.0 - np.exp(-(r_maj / R_bar)**2)
    theta_b_maj = np.arctan2(y_maj, x_maj)
    z_warp_maj = (A_w1 * (u_norm_maj**2) * np.cos(theta_b_maj - w_p1*t) + 
                  A_w2 * (u_norm_maj**3) * np.cos(2.0*theta_b_maj - w_p2*t)) * S_arm_maj
    zeta_maj = np.random.logistic(loc=0, scale=0.25, size=N_major)
    z_maj = z_warp_maj + zeta_maj * z0 * (1.0 + 0.15 * np.exp(r_maj / R_flare))

    # [4] 2대 부나선팔 (Minor Arms) - 💥 [경계링 제거] R=0부터 연속 생성
    r_min = np.random.gamma(shape=2.2, scale=0.32, size=N_minor)
    r_min = np.clip(r_min, 0.03, 2.0)
    phase_min = D * np.log(1.0 + r_min / R_bar)
    arm_choice_min = np.random.choice([np.pi/2.0, 3.0*np.pi/2.0], size=N_minor)
    dtheta_min = np.random.normal(0, sigma_minor, size=N_minor)
    phi_min = theta_spiral + phase_min + arm_choice_min + dtheta_min

    x_min = r_min * np.cos(phi_min)
    y_min = r_min * np.sin(phi_min)

    u_norm_min = r_min / 2.2
    S_arm_min = 1.0 - np.exp(-(r_min / R_bar)**2)
    theta_b_min = np.arctan2(y_min, x_min)
    z_warp_min = (A_w1 * (u_norm_min**2) * np.cos(theta_b_min - w_p1*t) + 
                  A_w2 * (u_norm_min**3) * np.cos(2.0*theta_b_min - w_p2*t)) * S_arm_min
    zeta_min = np.random.logistic(loc=0, scale=0.25, size=N_minor)
    z_min = z_warp_min + zeta_min * z0 * (1.0 + 0.15 * np.exp(r_min / R_flare))

    # [5] 오리온 가지 (Orion Spur)
    r_ori = np.random.normal(R_sun, 0.08, size=N_orion)
    r_ori = np.clip(r_ori, 0.5, 1.2)
    phase_ori = D * np.log(1.0 + r_ori / R_bar) + 0.35
    phi_ori = theta_spiral + phase_ori + np.random.normal(0, 0.12, size=N_orion)

    x_ori = r_ori * np.cos(phi_ori)
    y_ori = r_ori * np.sin(phi_ori)
    z_ori = np.random.normal(0, 0.02, size=N_orion)

    x_all = np.concatenate([x_b, x_base, x_maj, x_min, x_ori])
    y_all = np.concatenate([y_b, y_base, y_maj, y_min, y_ori])
    z_all = np.concatenate([z_b, z_base, z_maj, z_min, z_ori])

    # 천문학적 RGB 스펙트럼
    rgb_b = np.tile([1.0, 0.82, 0.42], (N_bulge, 1)) + np.random.normal(0, 0.02, (N_bulge, 3))

    r_base_norm = np.clip(r_base / 1.8, 0.0, 1.0)
    base_r = 0.82 - 0.25 * r_base_norm
    base_g = 0.85 - 0.20 * r_base_norm
    base_b = 0.92 - 0.10 * r_base_norm
    rgb_base = np.column_stack([base_r, base_g, base_b]) + np.random.normal(0, 0.02, (N_base_disk, 3))

    r_maj_norm = np.clip(r_maj / 1.8, 0.0, 1.0)
    maj_r = 0.20 + 0.15 * (1 - r_maj_norm)
    maj_g = 0.75 + 0.15 * (1 - r_maj_norm)
    maj_b = np.full(N_major, 1.00)
    rgb_maj = np.column_stack([maj_r, maj_g, maj_b]) + np.random.normal(0, 0.02, (N_major, 3))

    r_min_norm = np.clip(r_min / 1.8, 0.0, 1.0)
    min_r = 0.40 + 0.15 * (1 - r_min_norm)
    min_g = 0.70 + 0.15 * (1 - r_min_norm)
    min_b = np.full(N_minor, 0.95)
    rgb_min = np.column_stack([min_r, min_g, min_b]) + np.random.normal(0, 0.02, (N_minor, 3))

    rgb_ori = np.tile([0.50, 0.90, 1.00], (N_orion, 1)) + np.random.normal(0, 0.02, (N_orion, 3))

    rgb_all = np.clip(np.vstack([rgb_b, rgb_base, rgb_maj, rgb_min, rgb_ori]), 0.0, 1.0)
    color_all = np.clip(np.concatenate([
        np.full(N_bulge, 0.95),
        np.full(N_base_disk, 0.40),
        np.full(N_major, 0.85),
        np.full(N_minor, 0.65),
        np.full(N_orion, 0.90)
    ]), 0.0, 1.0)

    # 위성은하
    d_phi = w_lmc * t
    xl = lmc_0[0] * np.cos(d_phi) - lmc_0[1] * np.sin(d_phi) * 0.3
    yl = lmc_0[1] * np.cos(d_phi) + lmc_0[0] * np.sin(d_phi)
    zl = lmc_0[2] * np.cos(d_phi) + np.sin(d_phi) * 0.8

    xs = smc_0[0] * np.cos(d_phi) - smc_0[1] * np.sin(d_phi) * 0.3
    ys = smc_0[1] * np.cos(d_phi) + smc_0[0] * np.sin(d_phi)
    zs = smc_0[2] * np.cos(d_phi) + np.sin(d_phi) * 0.8

    return {
        "t": round(float(t), 2),
        "x": np.round(x_all, 4).tolist(),
        "y": np.round(y_all, 4).tolist(),
        "z": np.round(z_all, 4).tolist(),
        "color": np.round(color_all, 3).tolist(),
        "rgb": np.round(rgb_all, 3).tolist(),
        "landmarks": {
            "sun": [round(float(x_sun), 4), round(float(y_sun), 4), round(float(z_sun), 4)],
            "lmc": [round(float(xl), 4), round(float(yl), 4), round(float(zl), 4)],
            "smc": [round(float(xs), 4), round(float(ys), 4), round(float(zs), 4)]
        }
    }

times = np.linspace(0, t_max, num_steps)
frames_data = []

print("🚀 링(Ring) 아티팩트 완전 제거 및 부드러운 연결 수식 추출 중...")
for t in tqdm(times, desc="Exporting Ring-Free MW Model"):
    frames_data.append(generate_frame_particles(t))

data_package = {
    "metadata": {
        "title": "Ring-Free Continuous Milky Way Model",
        "xy_lim": xy_lim,
        "z_lim": z_lim,
        "xy_lim_ext": xy_lim_ext,
        "z_lim_ext": z_lim_ext,
        "visual": v
    },
    "frames": frames_data
}

output_json = "galaxy_data.json"
with open(output_json, 'w', encoding='utf-8') as f:
    json.dump(data_package, f)

print(f"\n✅ 중심부 고리 아티팩트 보정 JSON 완료: {output_json}")