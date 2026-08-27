"""
dashboard/app.py
=================
Streamlit dashboard for Smart Parking Space Allocation Using Reinforcement Learning.
Clean, compact, professional UI — no scrolling required.
"""

from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import streamlit as st

import config
from environment.parking_environment import ParkingEnvironment
from agent.q_learning_agent import QLearningAgent
from simulation.simulator import ParkingSimulator
from simulation.vehicle import Vehicle
from baselines.traditional_parking import NearestAvailableStrategy
from training.train import Trainer
from evaluation.evaluate import Evaluator

# ─────────────────────────────────────────────
# Page Setup
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="Smart Parking RL",
    page_icon="P",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

  /* Base font */
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
  .block-container { padding-top: 1.2rem !important; padding-bottom: 1rem !important; }

  /* Page header — inherits theme text colour */
  .page-title {
    font-size: 1.45rem;
    font-weight: 700;
    letter-spacing: -0.3px;
    margin-bottom: 0;
  }
  .page-sub {
    font-size: 0.84rem;
    opacity: 0.65;
    margin-top: 0.15rem;
    margin-bottom: 1rem;
  }

  /* Section labels */
  .sec-label {
    font-size: 0.73rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    color: #3A86D4;
    text-transform: uppercase;
    margin-bottom: 0.45rem;
    border-bottom: 1px solid rgba(58,134,212,0.25);
    padding-bottom: 0.3rem;
  }

  /* Metric cards — theme neutral */
  div[data-testid="metric-container"] {
    border: 1px solid rgba(128,128,128,0.2);
    border-radius: 8px;
    padding: 10px 14px !important;
  }
  div[data-testid="metric-container"] label {
    font-size: 0.7rem !important;
    font-weight: 500 !important;
    opacity: 0.7;
  }
  div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
    font-size: 1.1rem !important;
    font-weight: 600 !important;
  }

  /* Buttons */
  .stButton > button {
    background: #1B4F9E;
    color: #FFFFFF;
    border: 1px solid #2A6AD4;
    border-radius: 6px;
    font-size: 0.83rem;
    font-weight: 500;
    padding: 0.4rem 1.2rem;
    width: 100%;
    transition: background 0.15s;
  }
  .stButton > button:hover {
    background: #2A6AD4;
    border-color: #4C9BE8;
    color: #FFFFFF;
  }
  .stButton > button[kind="primary"] {
    background: #1B6E3E;
    border-color: #2DBE6C;
    color: #FFFFFF;
  }
  .stButton > button[kind="primary"]:hover {
    background: #24A854;
    color: #FFFFFF;
  }

  /* Alert boxes */
  .stAlert { font-size: 0.82rem; padding: 0.5rem 0.8rem; border-radius: 6px; }

  /* Sidebar — let Streamlit control the background (light/dark) */
  section[data-testid="stSidebar"] .block-container { padding-top: 1rem; }
  .sidebar-section {
    font-size: 0.71rem;
    font-weight: 600;
    letter-spacing: 0.07em;
    color: #3A86D4;
    text-transform: uppercase;
    margin: 1rem 0 0.4rem 0;
    padding-bottom: 0.2rem;
    border-bottom: 1px solid rgba(58,134,212,0.25);
  }

  /* Dataframe text */
  .stDataFrame { font-size: 0.8rem; }

  /* Tighten column gaps */
  div[data-testid="column"] { padding: 0 0.4rem; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────

with st.sidebar:
    st.markdown("### Smart Parking RL")
    st.markdown("*Q-Learning based space allocation*")

    st.markdown('<div class="sidebar-section">Parking Lot</div>', unsafe_allow_html=True)
    rows     = st.slider("Rows",    1, 6, config.LOT_ROWS,    key="s_rows")
    cols     = st.slider("Columns", 1, 6, config.LOT_COLS,    key="s_cols")
    vehicles = st.slider("Vehicles / episode", 5, 50, config.NUM_VEHICLES_PER_EPISODE, key="s_veh")

    st.markdown('<div class="sidebar-section">RL Hyperparameters</div>', unsafe_allow_html=True)
    episodes    = st.slider("Training episodes", 100, 2000, 500, step=100, key="s_ep")
    lr          = st.slider("Learning rate (alpha)",    0.01, 0.50, config.LEARNING_RATE,   step=0.01, key="s_lr")
    gamma       = st.slider("Discount factor (gamma)",  0.50, 0.99, config.DISCOUNT_FACTOR, step=0.01, key="s_gam")
    eps_decay   = st.slider("Epsilon decay",            0.990, 0.999, config.EPSILON_DECAY, step=0.001, format="%.3f", key="s_dec")
    seed        = st.number_input("Random seed", value=config.RANDOM_SEED, step=1, key="s_seed")

    st.markdown("---")
    st.caption("")

# ─────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────

defaults = {
    "env": None,
    "agent": None,
    "history": None,
    "rl_results": None,
    "trad_results": None,
    "demo_vehicle": None,
    "demo_info": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def get_env_agent():
    env   = ParkingEnvironment(rows=rows, cols=cols)
    agent = QLearningAgent(
        num_actions=env.num_spaces,
        learning_rate=lr,
        discount_factor=gamma,
        epsilon=config.EPSILON_START,
        epsilon_min=config.EPSILON_MIN,
        epsilon_decay=eps_decay,
    )
    return env, agent


def ensure_env():
    """Make sure a fresh, compatible env exists in session state."""
    if (st.session_state.env is None or
            st.session_state.env.rows != rows or
            st.session_state.env.cols != cols):
        st.session_state.env = ParkingEnvironment(rows=rows, cols=cols)
        st.session_state.env.reset(seed=seed)
        st.session_state.demo_info = None


# ─────────────────────────────────────────────
# Compact parking lot renderer
# ─────────────────────────────────────────────

def render_lot(env, highlight_id=None):
    """Return a compact matplotlib figure of the parking grid."""
    cell = 1.1          # cell size — keep it small
    fig_w = cols * cell + 1.0
    fig_h = rows * cell + 0.6
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor("#0D1421")
    ax.set_facecolor("#0D1421")

    COLORS = {
        "free":      "#1B6E3E",   # green
        "occupied":  "#7A1B1B",   # dark red
        "highlight": "#B8860B",   # amber
        "border":    "#2A3650",
        "text_dark": "#CCCCCC",
        "text_light": "#111111",
    }

    for sp in env.spaces:
        r, c = sp.row, sp.col
        if sp.space_id == highlight_id:
            fc, tc = COLORS["highlight"], COLORS["text_light"]
        elif sp.occupied:
            fc, tc = COLORS["occupied"],  COLORS["text_dark"]
        else:
            fc, tc = COLORS["free"],      COLORS["text_dark"]

        rect = mpatches.FancyBboxPatch(
            (c * cell + 0.08, (rows - r - 1) * cell + 0.08),
            cell - 0.16, cell - 0.16,
            boxstyle="round,pad=0.04",
            linewidth=1.2,
            edgecolor=COLORS["border"],
            facecolor=fc,
        )
        ax.add_patch(rect)

        # Space number
        ax.text(c * cell + cell / 2,
                (rows - r - 1) * cell + cell * 0.58,
                str(sp.space_id),
                ha="center", va="center",
                fontsize=8.5, fontweight="bold", color=tc)

        # Status label
        if sp.space_id == highlight_id:
            lbl = "NEW"
        elif sp.occupied:
            lbl = "OCC"
        else:
            lbl = "FREE"
        ax.text(c * cell + cell / 2,
                (rows - r - 1) * cell + cell * 0.28,
                lbl, ha="center", va="center",
                fontsize=5.5, color=tc)

    # ── IN label: top-left corner (Space 1, row=0, col=0) ──
    # Space 1 is at grid position (row=0, col=0) → rendered at y=(rows-1)*cell
    in_y = (rows - 0 - 1) * cell + cell / 2      # vertical centre of top row
    ax.text(-0.22, in_y, "IN",
            ha="right", va="center", fontsize=7.5,
            color="#4C9BE8", fontweight="bold")
    ax.annotate("", xy=(0.06, in_y), xytext=(-0.06, in_y),
                arrowprops=dict(arrowstyle="->", color="#4C9BE8", lw=1.3))
    ax.text(-0.22, in_y - cell * 0.3, f"(Space 1)",
            ha="right", va="center", fontsize=5, color="#4C9BE8")

    # ── OUT label: bottom-right corner (last space, row=rows-1, col=cols-1) ──
    last_space_id = rows * cols
    out_y = 0 + cell / 2                          # vertical centre of bottom row
    out_x = (cols - 1) * cell + cell / 2          # horizontal centre of last col
    ax.text(cols * cell + 0.22, out_y, "OUT",
            ha="left", va="center", fontsize=7.5,
            color="#FFD700", fontweight="bold")
    ax.annotate("", xy=(cols * cell + 0.08, out_y),
                xytext=(cols * cell - 0.02, out_y),
                arrowprops=dict(arrowstyle="->", color="#FFD700", lw=1.3))
    ax.text(cols * cell + 0.22, out_y - cell * 0.3, f"(Space {last_space_id})",
            ha="left", va="center", fontsize=5, color="#FFD700")

    ax.set_xlim(-0.55, cols * cell + 0.55)
    ax.set_ylim(-0.2, rows * cell + 0.15)
    ax.axis("off")

    # Legend
    handles = [
        mpatches.Patch(color=COLORS["free"],      label="Free"),
        mpatches.Patch(color=COLORS["occupied"],  label="Occupied"),
        mpatches.Patch(color=COLORS["highlight"], label="Just assigned"),
    ]
    ax.legend(handles=handles, loc="lower center",
              bbox_to_anchor=(0.5, -0.14), ncol=3,
              fontsize=6.5, framealpha=0, labelcolor="#AAAAAA")

    fig.tight_layout(pad=0.3)
    return fig


# ─────────────────────────────────────────────
# Page header
# ─────────────────────────────────────────────

st.markdown("## Smart Parking Space Allocation")
st.markdown("Reinforcement Learning (Q-Learning) vs Traditional Nearest-Available Strategy")

# ─────────────────────────────────────────────
# Top row: Lot + Stats | Training
# ─────────────────────────────────────────────

left_col, right_col = st.columns([2, 3], gap="medium")

# ── Left: Parking Lot ──────────────────────

with left_col:
    st.markdown('<div class="sec-label">Parking Lot</div>', unsafe_allow_html=True)

    ensure_env()
    env_d    = st.session_state.env
    hi_space = (st.session_state.demo_info or {}).get("assigned_space")

    fig_lot = render_lot(env_d, highlight_id=hi_space)
    st.pyplot(fig_lot, use_container_width=True)
    plt.close(fig_lot)

    occ   = sum(1 for s in env_d.spaces if s.occupied)
    total = env_d.num_spaces
    free  = total - occ

    m1, m2, m3 = st.columns(3)
    m1.metric("Total",    total)
    m2.metric("Occupied", occ)
    m3.metric("Free",     free)

    if st.button("Reset Lot", key="btn_reset_lot_top"):
        st.session_state.env.reset(seed=seed)
        st.session_state.demo_info    = None
        st.session_state.demo_vehicle = None
        st.rerun()

# ── Right: Training ─────────────────────────

with right_col:
    st.markdown('<div class="sec-label">RL Training</div>', unsafe_allow_html=True)

    t_col1, t_col2 = st.columns([1, 2], gap="small")

    with t_col1:
        st.write(f"Lot: {rows}x{cols} = **{rows*cols}** spaces")
        st.write(f"Episodes: **{episodes}**")
        st.write(f"Alpha: **{lr}** | Gamma: **{gamma}**")
        st.write(f"Vehicles/ep: **{vehicles}**")

        if st.button("Train Agent", key="btn_train"):
            with st.spinner(f"Training {episodes} episodes..."):
                np.random.seed(seed)
                env_t, agent_t = get_env_agent()
                sim_t = ParkingSimulator(env_t, num_vehicles=vehicles,
                                         pre_occupy_fraction=0.2)
                trainer = Trainer(env=env_t, agent=agent_t, simulator=sim_t,
                                  num_episodes=episodes,
                                  save_path=os.path.join(config.MODELS_DIR,
                                                         "q_table_dashboard.pkl"),
                                  verbose=0)
                history = trainer.train(seed=seed)
                st.session_state.history = history
                st.session_state.agent   = agent_t
                # Reset env to empty after training
                env_t.reset(seed=seed)
                st.session_state.env          = env_t
                st.session_state.demo_info    = None
                st.session_state.demo_vehicle = None
                # Evaluate
                ev_env = ParkingEnvironment(rows=rows, cols=cols)
                ev_sim = ParkingSimulator(ev_env, num_vehicles=vehicles)
                ev     = Evaluator(ev_env, ev_sim, seeds=config.EVAL_SEEDS[:3])
                st.session_state.rl_results   = ev.evaluate_rl(agent_t)
                st.session_state.trad_results = ev.evaluate_traditional()
            st.success("Training complete. Lot reset and ready.")
            st.rerun()

    with t_col2:
        if st.session_state.history is not None:
            hist    = st.session_state.history
            rewards = hist.episode_rewards
            eps_v   = hist.epsilon_values

            fig_train, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 4.5), sharex=True)
            fig_train.patch.set_facecolor("#0D1421")
            for ax in (ax1, ax2):
                ax.set_facecolor("#141B2D")
                for sp in ax.spines.values():
                    sp.set_color("#2A3650")
                ax.tick_params(colors="#AAAAAA", labelsize=8)
                ax.grid(True, color="#1E2D4A", linewidth=0.5)

            # Reward with moving average
            ax1.plot(rewards, color="#4C9BE8", linewidth=0.6, alpha=0.4)
            w = min(50, max(1, len(rewards) // 10))
            if len(rewards) >= w:
                ma = np.convolve(rewards, np.ones(w)/w, mode="valid")
                ax1.plot(range(w-1, len(rewards)), ma, color="#4CC9F0", linewidth=2.0, label=f"Moving avg")
            ax1.set_ylabel("Reward", color="#CCCCCC", fontsize=9)
            ax1.set_title("Reward curve (raw + moving average)", color="#DDDDDD", fontsize=9, pad=5)
            ax1.legend(fontsize=8, framealpha=0.3, labelcolor="#CCCCCC")

            # Epsilon
            ax2.plot(eps_v, color="#FFD700", linewidth=1.5)
            ax2.set_ylabel("Epsilon", color="#CCCCCC", fontsize=9)
            ax2.set_xlabel("Episode", color="#CCCCCC", fontsize=9)
            ax2.set_title("Epsilon decay over training", color="#DDDDDD", fontsize=9, pad=5)
            ax2.set_ylim(0, 1.05)

            fig_train.tight_layout(pad=0.8)
            st.pyplot(fig_train, use_container_width=True)
            plt.close(fig_train)

            m = hist.summary()
            c1, c2 = st.columns(2)
            c1.metric("Avg Reward (last 100)", f"{m['avg_reward_last_100']:.1f}")
            c2.metric("Q-Table States",        len(st.session_state.agent.q_table))
        else:
            st.info("Click 'Train Agent' to start training.")

# ─────────────────────────────────────────────
# Middle row: Allocate vehicle | Result
# ─────────────────────────────────────────────

st.markdown("---")
st.markdown('<div class="sec-label">Vehicle Allocation</div>', unsafe_allow_html=True)

a_col1, a_col2 = st.columns([1, 2], gap="medium")

with a_col1:
    v_duration = st.slider("Parking duration (min)", 5, 180, 45, key="v_dur")
    use_rl     = st.checkbox("Use trained RL agent", value=True)

    env_a = st.session_state.env
    if env_a is not None:
        occ_a = sum(1 for s in env_a.spaces if s.occupied)
        if occ_a == env_a.num_spaces:
            st.warning(f"Lot full ({occ_a}/{env_a.num_spaces}). Reset to allocate.")
        else:
            st.caption(f"{env_a.num_spaces - occ_a}/{env_a.num_spaces} spaces free")

    btn_alloc, btn_reset = st.columns(2)
    with btn_alloc:
        alloc_clicked = st.button("Allocate", type="primary", key="btn_allocate")
    with btn_reset:
        reset_clicked = st.button("Reset Lot", key="btn_reset_lot_alloc")

    if reset_clicked:
        ensure_env()
        st.session_state.env.reset(seed=seed)
        st.session_state.demo_info    = None
        st.session_state.demo_vehicle = None
        st.rerun()

    if alloc_clicked:
        ensure_env()
        env_a = st.session_state.env

        # Auto-reset if full
        if env_a.is_full():
            env_a.reset(seed=seed)
            st.session_state.demo_info = None

        valid = env_a.get_valid_actions()
        if not valid:
            st.error("No free spaces available.")
        else:
            v = Vehicle(
                vehicle_id=f"V{np.random.randint(1000, 9999)}",
                arrival_time=float(time.time()),
                expected_duration=float(v_duration),
            )
            state = env_a.get_state(v)

            if use_rl and st.session_state.agent is not None:
                st.session_state.agent.epsilon = 0.0
                action = st.session_state.agent.select_action(state, valid, greedy=True)
            else:
                action = NearestAvailableStrategy().select_action(env_a, v)

            _, reward, _, info = env_a.step(action, v)
            st.session_state.demo_vehicle = v
            st.session_state.demo_info    = info
            st.rerun()

with a_col2:
    if st.session_state.demo_info and st.session_state.demo_vehicle:
        info = st.session_state.demo_info
        v    = st.session_state.demo_vehicle

        st.markdown(f"**Allocation result for vehicle {v.vehicle_id}**")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Assigned Space",  f"Space {info.get('assigned_space', '-')}")
        c2.metric("Search Distance", f"{info.get('search_distance', '-')} steps")
        c3.metric("Duration",        f"{v.expected_duration:.0f} min")
        c4.metric("Class",           v.duration_label.capitalize())

        c5, c6, c7 = st.columns(3)
        base   = info.get("reward_base", 0)
        d_pen  = info.get("reward_dist_penalty", 0)
        c_pen  = info.get("reward_cong_penalty", 0)
        u_bon  = info.get("reward_util_bonus", 0)
        total_r = base + d_pen + c_pen + u_bon
        c5.metric("Base reward",         f"+{base:.1f}")
        c6.metric("Distance penalty",    f"{d_pen:.2f}")
        c7.metric("Total reward",        f"{total_r:.2f}")

        strategy_used = "RL Agent" if (use_rl and st.session_state.agent) else "Nearest-Available"
        st.caption(f"Strategy used: **{strategy_used}** | Congestion penalty: {c_pen:.2f}")
    else:
        st.info("Set duration and click 'Allocate' to assign a vehicle.")

# ─────────────────────────────────────────────
# Bottom row: Comparison
# ─────────────────────────────────────────────

st.markdown("---")
st.markdown('<div class="sec-label">Performance Comparison — RL vs Traditional</div>', unsafe_allow_html=True)

if st.session_state.rl_results and st.session_state.trad_results:
    rl   = st.session_state.rl_results
    trad = st.session_state.trad_results

    import pandas as pd

    table_data = {
        "Metric":       ["Avg Search Distance", "Avg Congestion", "Space Utilisation"],
        "Traditional":  [f"{trad.avg_search_distance_mean:.3f} +/- {trad.avg_search_distance_std:.3f}",
                         f"{trad.avg_congestion_mean:.3f} +/- {trad.avg_congestion_std:.3f}",
                         f"{trad.space_utilisation_mean:.3f} +/- {trad.space_utilisation_std:.3f}"],
        "Q-Learning":   [f"{rl.avg_search_distance_mean:.3f} +/- {rl.avg_search_distance_std:.3f}",
                         f"{rl.avg_congestion_mean:.3f} +/- {rl.avg_congestion_std:.3f}",
                         f"{rl.space_utilisation_mean:.3f} +/- {rl.space_utilisation_std:.3f}"],
    }
    df = pd.DataFrame(table_data)

    tbl_col, chart_col = st.columns([2, 3], gap="medium")

    with tbl_col:
        st.dataframe(df, use_container_width=True, hide_index=True)
        # Improvement notes
        def pct(trad_v, rl_v, lower_better=True):
            if abs(trad_v) < 1e-9:
                return "N/A"
            imp = ((trad_v - rl_v) / trad_v * 100) if lower_better else ((rl_v - trad_v) / trad_v * 100)
            sign = "better" if imp > 0 else "worse"
            return f"{abs(imp):.1f}% {sign}"

        st.caption(f"Search distance: RL is {pct(trad.avg_search_distance_mean, rl.avg_search_distance_mean)}")
        st.caption(f"Congestion: RL is {pct(trad.avg_congestion_mean, rl.avg_congestion_mean)}")
        st.caption(f"Utilisation: RL is {pct(trad.space_utilisation_mean, rl.space_utilisation_mean, lower_better=False)}")

    with chart_col:
        metrics_bar = [
            ("Search Distance", trad.avg_search_distance_mean, rl.avg_search_distance_mean),
            ("Congestion",      trad.avg_congestion_mean,      rl.avg_congestion_mean),
            ("Utilisation",     trad.space_utilisation_mean,   rl.space_utilisation_mean),
        ]

        fig_cmp, axes_cmp = plt.subplots(1, 3, figsize=(10, 3.8))
        fig_cmp.patch.set_facecolor("#0D1421")

        for ax, (title, tv, rv) in zip(axes_cmp, metrics_bar):
            ax.set_facecolor("#141B2D")
            for sp in ax.spines.values():
                sp.set_color("#2A3650")
            bars = ax.bar(["Traditional", "Q-Learning"], [tv, rv],
                          color=["#7A3B1E", "#1B4F9E"],
                          width=0.45, edgecolor="#2A3650", linewidth=0.8)
            for bar, val in zip(bars, [tv, rv]):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + max(tv, rv) * 0.03,
                        f"{val:.3f}",
                        ha="center", va="bottom",
                        fontsize=8.5, color="#DDDDDD", fontweight="bold")
            ax.set_title(title, color="#DDDDDD", fontsize=10, pad=6)
            ax.tick_params(colors="#AAAAAA", labelsize=8)
            ax.set_ylim(0, max(tv, rv) * 1.28)
            ax.grid(True, axis="y", color="#1E2D4A", linewidth=0.5)

        fig_cmp.tight_layout(pad=1.2)
        st.pyplot(fig_cmp, use_container_width=True)
        plt.close(fig_cmp)
else:
    st.info("Train the agent first to see the comparison here.")

