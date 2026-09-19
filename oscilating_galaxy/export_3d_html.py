import os
import json
import numpy as np
import plotly.graph_objects as go
from tqdm import tqdm  # 진행도 바

# 실행 위치 고정
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# 1. Config 설정 로드
with open('config.json', 'r', encoding='utf-8') as f:
    config = json.load(f)

p = config['physics']
t_max = config['t_max'] * 2.5  # Warp 기동 관찰용 타임스케일 확장

xy_lim = p['xy_lim']
z_lim = p['z_lim']
Rd = p['Rd']
z0 = p['z0']
R_flare = p['R_flare']
V_rot = p['V_rot']
w_0 = p['w_0']
q_bar = p['q_bar']
n_bar = p['n_bar']
eps_bar = p['eps_bar']
A_w1 = p['A_w1']
A_w2 = p['A_w2']
w_p1 = p['w_p1']
w_p2 = p['w_p2']
m = p['m']
D = p['D']
eps = p['eps']

# 공명 반경 및 물리 매개변수 연산
R_cr = V_rot / w_0
R_bar = 0.85 * R_cr
b_bar = q_bar * R_bar
R_olr = (1.0 + 1.0 / np.sqrt(2.0)) * R_cr
a_b = 0.20 * R_bar
rho_b0 = eps_bar * 1.4
q_b = 0.70
R_taper = 1.85

# gnuplot 팔레트 정의 (0.0 ~ 1.6)
gnuplot_colorscale = [
    [0.00, "#05050a"],
    [0.15, "#122040"],
    [0.35, "#2d70a0"],
    [0.60, "#50c8b4"],
    [0.82, "#f0d870"],
    [1.00, "#ffffff"]
]

target_particles = 36000

# 2. 프레임별 밀도파 밀착 입자 생성 함수
def generate_frame_particles(t, seed=42):
    np.random.seed(seed)
    
    # 💥 [핵심 수정 1] 2D 면적 밀도 모사를 위한 Gamma(shape=2.0) 분포 사용
    # 동심원 아티팩트 및 중심부 1/r 발산(눈부심) 완벽 제거
    N_cand = int(target_particles * 2.2)
    r_cand = np.random.gamma(shape=2.0, scale=Rd, size=N_cand)
    r_cand = r_cand[(r_cand > 0.03) & (r_cand < R_taper)]
    phi_cand = np.random.uniform(0, 2 * np.pi, size=len(r_cand))

    x_cand = r_cand * np.cos(phi_cand)
    y_cand = r_cand * np.sin(phi_cand)

    # 💥 [핵심 수정 2] 프레임 시간 t에서의 막대/나선팔 밀도파 위치 계산
    xb_c = x_cand * np.cos(w_0 * t) + y_cand * np.sin(w_0 * t)
    yb_c = -x_cand * np.sin(w_0 * t) + y_cand * np.cos(w_0 * t)
    theta_b_c = np.arctan2(yb_c, xb_c)

    sr_c = 1.0 - np.exp(-(r_cand / R_bar)**2)
    phase_rot_c = D * np.log(1.0 + r_cand / R_bar) * sr_c
    arm_decay_c = np.exp(-((r_cand - R_bar) / (R_olr - R_bar))**2)
    r_bar_ellip_c = np.sqrt((xb_c / R_bar)**2 + (yb_c / b_bar)**2)

    rho_bar_c = eps_bar * np.exp(-r_bar_ellip_c**n_bar)
    rho_arm_c = eps * arm_decay_c * np.cos(m * theta_b_c + phase_rot_c) * sr_c

    weight = 1.0 + rho_bar_c + rho_arm_c
    prob = weight / (1.0 + eps_bar + eps)

    accept = np.random.rand(len(prob)) < prob
    x_d, y_d, r_d = x_cand[accept], y_cand[accept], r_cand[accept]
    
    # 수직 위치 및 Warp 계산
    zeta_d = np.random.logistic(loc=0.0, scale=0.30, size=len(r_d))
    u_norm = r_d / xy_lim
    sr_d = 1.0 - np.exp(-(r_d / R_bar)**2)
    
    xb_d = x_d * np.cos(w_0 * t) + y_d * np.sin(w_0 * t)
    yb_d = -x_d * np.sin(w_0 * t) + y_d * np.cos(w_0 * t)
    theta_b_d = np.arctan2(yb_d, xb_d)

    # 나선팔 양끝 휘어짐 (Warp)
    z_w_d = (A_w1 * (u_norm**2) * np.cos(theta_b_d - w_p1*t) + 
             A_w2 * (u_norm**3) * np.cos(2.0*theta_b_d - w_p2*t)) * sr_d
    H_scale_d = z0 * (1.0 + 0.15 * np.exp(r_d / R_flare))
    z_d = z_w_d + zeta_d * H_scale_d

    # Bulge 입자 (소프트 코어로 중심부 눈부심 방지)
    n_bulge = int(len(r_d) * 0.08)
    r_b = np.random.gamma(shape=1.5, scale=a_b * 0.5, size=n_bulge * 2)
    r_b = r_b[r_b < 0.4][:n_bulge]
    u_b = np.random.uniform(-1, 1, size=len(r_b))
    phi_b = np.random.uniform(0, 2 * np.pi, size=len(r_b))

    x_b = r_b * np.sqrt(1 - u_b**2) * np.cos(phi_b)
    y_b = r_b * np.sqrt(1 - u_b**2) * np.sin(phi_b)
    z_b = r_b * u_b * q_b

    # 전체 결합
    x_all = np.concatenate([x_b, x_d])
    y_all = np.concatenate([y_b, y_d])
    z_all = np.concatenate([z_b, z_d])

    # 순수 gnuplot proj_top 수식 평가
    R_all = np.sqrt(x_all**2 + y_all**2)
    xb_all = x_all * np.cos(w_0 * t) + y_all * np.sin(w_0 * t)
    yb_all = -x_all * np.sin(w_0 * t) + y_all * np.cos(w_0 * t)
    theta_b_all = np.arctan2(yb_all, xb_all)

    sr_all = 1.0 - np.exp(-(R_all / R_bar)**2)
    phase_rot_all = D * np.log(1.0 + R_all / R_bar) * sr_all
    arm_decay_all = np.exp(-((R_all - R_bar) / (R_olr - R_bar))**2)
    r_bar_ellip_all = np.sqrt((xb_all / R_bar)**2 + (yb_all / b_bar)**2)

    rho_bar_all = eps_bar * np.exp(-r_bar_ellip_all**n_bar)
    rho_arm_all = eps * arm_decay_all * np.cos(m * theta_b_all + phase_rot_all) * sr_all

    Sigma_bulge_all = (2.0 * a_b * rho_b0 * q_b / 3.0) / ((1.0 + (R_all/a_b)**2)**2)
    Sigma_disk_all = np.exp(-R_all / Rd) * (1.0 + rho_bar_all + rho_arm_all)

    proj_top_all = Sigma_bulge_all + Sigma_disk_all

    return x_all.tolist(), y_all.tolist(), z_all.tolist(), proj_top_all.tolist()

# 3. 프레임 연산 및 tqdm 진행 바 적용
num_steps = 25
times = np.linspace(0, t_max, num_steps)

slider_steps = []
initial_data = None

print("🚀 3D 파티클 애니메이션 연산 중 (동심원 제거 & Warp 꼬리 보정)...")
for idx, t in enumerate(tqdm(times, desc="Generating Frames", unit="frame")):
    px, py, pz, p_density = generate_frame_particles(t)
    if idx == 0:
        initial_data = (px, py, pz, p_density)
        
    slider_steps.append(dict(
        method="restyle",
        args=[{"x": [px], "y": [py], "z": [pz], "marker.color": [p_density]}, [0]],
        label=f"{t:.1f}"
    ))

fig = go.Figure(
    data=[go.Scatter3d(
        x=initial_data[0],
        y=initial_data[1],
        z=initial_data[2],
        mode='markers',
        marker=dict(
            size=1.2,
            color=initial_data[3],
            colorscale=gnuplot_colorscale,
            cmin=0.0,
            cmax=1.6,
            opacity=0.45
        )
    )]
)

fig.update_layout(
    title=dict(text="Gnuplot Physics Particle Viewer (Cleaned Core & Persistent Warp Tails)", font=dict(color="#ffffff", size=18)),
    paper_bgcolor="#05050a",
    plot_bgcolor="#05050a",
    scene=dict(
        xaxis=dict(title="X", range=[-xy_lim, xy_lim], backgroundcolor="#05050a", gridcolor="#1a1a2e"),
        yaxis=dict(title="Y", range=[-xy_lim, xy_lim], backgroundcolor="#05050a", gridcolor="#1a1a2e"),
        zaxis=dict(title="Z", range=[-z_lim, z_lim], backgroundcolor="#05050a", gridcolor="#1a1a2e"),
        aspectratio=dict(x=1, y=1, z=0.55),
        camera=dict(eye=dict(x=1.5, y=-1.5, z=0.65))
    ),
    sliders=[dict(
        active=0,
        currentvalue={"prefix": "Time t = ", "font": {"color": "#ffffff"}},
        pad={"t": 30},
        steps=slider_steps,
        font=dict(color="#ffffff")
    )]
)

output_html = "galaxy_3d_viewer.html"
fig.write_html(output_html)
print(f"\n✅ 동심원 제거 및 Warp 꼬리 보정 완료: {output_html}")