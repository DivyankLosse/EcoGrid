"""
EcoGrid-OpenEnv — Streamlit Dashboard

A 3-panel interactive dashboard for visualizing the RL environment, 
demonstrating the difference between random, heuristic, and trained agents.
Designed for HuggingFace Spaces.
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import json
import os
import importlib.util

from env.environment import EcoGridEnv
from models.schemas import GridAction
from baseline import heuristic_agent, local_llm_agent, load_trained_model, LORA_DIR, is_lora_valid

# Use wide mode with a custom icon
st.set_page_config(page_title="EcoGrid Dashboard", layout="wide", page_icon="🌍")

@st.cache_data
def init_llm_model():
    """Fast availability check (no heavyweight model load)."""
    required_files = (
        "adapter_config.json",
        "adapter_model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    )
    files_ok = is_lora_valid()
    deps_ok = (
        importlib.util.find_spec("transformers") is not None
        and importlib.util.find_spec("peft") is not None
        and importlib.util.find_spec("torch") is not None
    )
    return files_ok and deps_ok

TRAINED_AVAILABLE = init_llm_model()

def load_reward_curve():
    try:
        if os.path.exists("./logs/reward_curve.json"):
            with open("./logs/reward_curve.json", "r") as f:
                return json.load(f)
    except:
        pass
    return []

def random_agent(state) -> GridAction:
    import random
    ren = random.uniform(0, 0.8)
    foss = random.uniform(0, 1.0 - ren)
    bat = random.uniform(-1, 1)
    return GridAction(renewable_ratio=ren, fossil_ratio=foss, battery_action=bat)

def trained_agent(state) -> GridAction:
    # Uses the real LLM inference if LoRA is available!
    return local_llm_agent(state, st.session_state.current_task)

def init_session():
    if "env" not in st.session_state:
        st.session_state.env = EcoGridEnv()
        st.session_state.current_task = "medium"
        st.session_state.state = st.session_state.env.reset(task="medium", seed=42)
        st.session_state.history = []
        st.session_state.cumulative_reward = 0.0
        st.session_state.trained_runtime_checked = False
        st.session_state.trained_runtime_ready = False
        st.session_state.trained_fallback_used = False

def step_env(agent_type):
    env = st.session_state.env
    state = st.session_state.state
    
    if env.is_done:
        return
        
    if agent_type == "Random Agent":
        action = random_agent(state)
    elif agent_type == "Heuristic Rule-Based":
        action = heuristic_agent(state, st.session_state.current_task)
    else: # Trained
        if not st.session_state.trained_runtime_checked:
            model, _ = load_trained_model()
            st.session_state.trained_runtime_checked = True
            st.session_state.trained_runtime_ready = model is not None

        if st.session_state.trained_runtime_ready:
            action = trained_agent(state)
        else:
            st.session_state.trained_fallback_used = True
            action = heuristic_agent(state, st.session_state.current_task)
        
    result = env.step(action)
    st.session_state.state = result.observation
    st.session_state.cumulative_reward += result.reward
    
    # Save history for plotting
    log_entry = {
        "step": env.current_step,
        "demand": state.demand,
        "reward": result.reward,
        "cost_score": result.info["reward_breakdown"]["cost_score"],
        "carbon_score": result.info["reward_breakdown"]["carbon_score"],
        "stability_score": result.info["reward_breakdown"]["stability_score"],
        "emissions": result.info["carbon_emitted_step"]
    }
    st.session_state.history.append(log_entry)

init_session()

# ─── THEME TOKENS ───
COLOR_TEXT = "#f8fafc"
COLOR_MUTED = "#94a3b8"
COLOR_GRID = "rgba(255, 255, 255, 0.05)"
COLOR_PRIMARY = "#00f2fe"  # Vibrant teal
COLOR_SECONDARY = "#4facfe" # Soft blue
COLOR_WARN = "#facc15"     # Yellow
COLOR_DANGER = "#ff4b4b"   # Red/Pink
COLOR_SUCCESS = "#00f260"  # Green
COLOR_PURPLE = "#c084fc"   # Accent purple

# ─── SIDEBAR CONTROL PANEL ───
with st.sidebar:
    st.markdown("""
        <div style='text-align: center; padding-bottom: 20px;'>
            <h2 style='margin: 0; color: #00f2fe; font-weight: 800; letter-spacing: -1px;'>⚡ CONTROL ROOM</h2>
            <p style='color: #94a3b8; font-size: var(--fs-sm); margin-top: 5px; text-transform: uppercase; letter-spacing: 1px;'>EcoGrid Intelligence Unit</p>
        </div>
    """, unsafe_allow_html=True)
    
    task_labels = {"easy": "Easy (No Battery, Flat Demand)", "medium": "Medium (Small Battery, Spikes)", "hard": "Hard (Carbon Cap, High Volatility)"}
    task = st.selectbox(
        "SIMULATION DIFFICULTY", 
        ["easy", "medium", "hard"], 
        index=1,
        format_func=lambda x: task_labels[x],
        help="Changes the weather volatility, demand curves, and carbon constraints."
    )
    
    if task != st.session_state.current_task:
        st.session_state.current_task = task
        st.session_state.env = EcoGridEnv()
        st.session_state.state = st.session_state.env.reset(task=task, seed=42)
        st.session_state.history = []
        st.session_state.cumulative_reward = 0.0
        st.session_state.trained_runtime_checked = False
        st.session_state.trained_runtime_ready = False
        st.session_state.trained_fallback_used = False
        
    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    
    agent_options = ["Random Agent", "Heuristic Rule-Based"]
    if TRAINED_AVAILABLE:
        agent_options.append("AI Agent (Trained LoRA)")
    agent = st.radio(
        "ACTIVE INTELLIGENCE", 
        agent_options, 
        index=1,
        help="Select which intelligence is controlling the grid."
    )
    
    if not TRAINED_AVAILABLE:
        st.markdown("""
            <div style='background: rgba(255, 75, 75, 0.1); border: 1px solid rgba(255, 75, 75, 0.2); padding: 12px; border-radius: 10px; margin: 10px 0;'>
                <p style='color: #ff4b4b; font-size: var(--fs-sm); margin: 0;'>⚠️ <b>AI weights missing.</b> LFS pull required for LoRA inference.</p>
            </div>
        """, unsafe_allow_html=True)
    elif st.session_state.trained_fallback_used and not st.session_state.trained_runtime_ready:
        st.markdown("""
            <div style='background: rgba(255, 75, 75, 0.1); border: 1px solid rgba(255, 75, 75, 0.2); padding: 12px; border-radius: 10px; margin: 10px 0;'>
                <p style='color: #ff4b4b; font-size: var(--fs-sm); margin: 0;'>🚨 <b>Runtime Error.</b> Falling back to heuristic baseline.</p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)
    
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("▶ Step Once", use_container_width=True):
            step_env(agent)
    with col_btn2:
        if st.button("⏩ Run Full", use_container_width=True):
            while not st.session_state.env.is_done:
                step_env(agent)
                
    if st.button("🔄 Reset Simulation", use_container_width=True):
        st.session_state.env = EcoGridEnv()
        st.session_state.state = st.session_state.env.reset(task=task, seed=42)
        st.session_state.history = []
        st.session_state.cumulative_reward = 0.0
        st.session_state.trained_runtime_checked = False
        st.session_state.trained_runtime_ready = False
        st.session_state.trained_fallback_used = False

# ─── HERO ───
st.markdown("""
<nav class="eg-nav">
    <span class="eg-mark">EcoGrid</span>
    <div class="eg-links">
        <a href="https://github.com/DivyankLosse/EcoGrid" target="_blank" rel="noopener">Repo</a>
        <a href="https://github.com/DivyankLosse/EcoGrid/blob/main/BLOG.md" target="_blank" rel="noopener">Write-up</a>
        <a href="https://github.com/DivyankLosse/EcoGrid/blob/main/README.md#reproducible-benchmarks" target="_blank" rel="noopener">Benchmarks</a>
    </div>
</nav>
<div class="eg-pre" aria-hidden="true"><span>EcoGrid</span></div>
<section class="eg-hero">
    <h1 class="eg-title eg-rise" style="--d: 0.95s">EcoGrid</h1>
    <div class="eg-row">
        <p class="eg-lede eg-rise" style="--d: 1.1s">A reinforcement-learning environment where an agent balances solar, wind, fossil power and a battery to meet demand. The hard task adds a carbon cap.</p>
        <a class="eg-cta eg-rise" style="--d: 1.25s" href="https://github.com/DivyankLosse/EcoGrid/blob/main/README.md#reproducible-benchmarks" target="_blank" rel="noopener">See the benchmark numbers ↗</a>
    </div>
</section>
""", unsafe_allow_html=True)

if TRAINED_AVAILABLE and st.session_state.trained_runtime_ready:
    st.markdown("""
        <div style='background: rgba(0, 242, 96, 0.05); border: 1px solid rgba(0, 242, 96, 0.2); padding: 8px 15px; border-radius: 50px; display: inline-flex; align-items: center; gap: 8px; margin-bottom: 20px;'>
            <div style='width: 8px; height: 8px; background: #00f260; border-radius: 50%; box-shadow: 0 0 10px #00f260;'></div>
            <span style='color: #00f260; font-size: var(--fs-sm); font-weight: 600;'>TRAINED LORA ACTIVE</span>
        </div>
    """, unsafe_allow_html=True)

col_live, col_reward, col_emissions = st.columns(3)

# ─── PANEL 1: LIVE GRID STATE ───
with col_live:
    with st.container(border=True):
        st.markdown('<div class="panel-title">📡 Live Grid State</div>', unsafe_allow_html=True)
        st.markdown('<p class="panel-subtitle">Real-time supply and demand metrics.</p>', unsafe_allow_html=True)
        state = st.session_state.state
        
        # Timestep Metric
        ep_len = st.session_state.env.get_task_config(st.session_state.current_task)['episode_length']
        progress_pct = (state.time_step / ep_len) * 100
        st.markdown(f"""
            <div class="metric-card">
                <span class="metric-label">Timestep Progress</span>
                <div style='display: flex; align-items: baseline; gap: 10px;'>
                    <span class="metric-value">{state.time_step}</span>
                    <span style="color:#94a3b8; font-size: var(--fs-md); font-weight: 500;">/ {ep_len}</span>
                </div>
                <div style='width: 100%; height: 4px; background: rgba(255,255,255,0.05); border-radius: 2px; margin-top: 12px;'>
                    <div style='width: {progress_pct}%; height: 100%; background: linear-gradient(90deg, #00f2fe, #4facfe); border-radius: 2px; box-shadow: 0 0 10px rgba(0, 242, 254, 0.3);'></div>
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        # Battery Gauge
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = state.battery_level * 100,
            number = {'suffix': "%", 'font': {'color': COLOR_TEXT, 'size': 28, 'family': 'IBM Plex Sans'}},
            title = {'text': "Battery Charge State", 'font': {'size': 14, 'color': COLOR_MUTED}},
            gauge = {
                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': COLOR_GRID},
                'bar': {'color': COLOR_PRIMARY, 'thickness': 0.25},
                'bgcolor': "rgba(0,0,0,0)",
                'borderwidth': 0,
                'steps': [
                    {'range': [0, 20], 'color': "rgba(255, 75, 75, 0.15)"},
                    {'range': [80, 100], 'color': "rgba(0, 242, 96, 0.15)"}
                ]
            }
        ))
        fig.update_layout(height=180, margin=dict(l=25, r=25, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)", font={'family': 'Inter'})
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
        
        # Capacity Bars
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(name='Demand', x=['DEMAND'], y=[state.demand], marker_color=COLOR_DANGER, opacity=0.9, marker_line_width=0, hoverinfo="y+name"))
        fig2.add_trace(go.Bar(name='Solar', x=['SOLAR'], y=[state.solar_capacity * 100], marker_color=COLOR_WARN, opacity=0.9, marker_line_width=0, hoverinfo="y+name"))
        fig2.add_trace(go.Bar(name='Wind', x=['WIND'], y=[state.wind_capacity * 100], marker_color=COLOR_SECONDARY, opacity=0.9, marker_line_width=0, hoverinfo="y+name"))
        
        fig2.update_layout(
            height=200, margin=dict(l=10, r=10, t=10, b=20), barmode='group', showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            yaxis=dict(gridcolor=COLOR_GRID, showticklabels=False, zeroline=False),
            xaxis=dict(tickfont=dict(color=COLOR_MUTED, size=12, family='IBM Plex Sans'), zeroline=False),
            font=dict(family='Inter')
        )
        st.plotly_chart(fig2, use_container_width=True, config={'displayModeBar': False})

# ─── PANEL 2: AGENT PERFORMANCE ───
with col_reward:
    with st.container(border=True):
        st.markdown('<div class="panel-title">📈 Performance Analytics</div>', unsafe_allow_html=True)
        st.markdown('<p class="panel-subtitle">Multi-objective optimization scoring.</p>', unsafe_allow_html=True)
        
        if st.session_state.history:
            df = pd.DataFrame(st.session_state.history)
            
            # Area Chart for Overall Reward
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(
                x=df['step'], y=df['reward'], mode='lines', fill='tozeroy', 
                name='Step Reward', 
                line=dict(color=COLOR_PRIMARY, width=3), 
                fillcolor='rgba(0, 242, 254, 0.15)',
                hovertemplate="Step %{x}<br>Reward: %{y:.2f}<extra></extra>"
            ))
            fig3.update_layout(
                title=dict(text="CUMULATIVE STEP REWARD", font=dict(color=COLOR_MUTED, size=12, family='IBM Plex Sans')),
                height=190, margin=dict(l=10, r=10, t=35, b=10),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(gridcolor=COLOR_GRID, color=COLOR_MUTED, zeroline=False),
                yaxis=dict(gridcolor=COLOR_GRID, color=COLOR_MUTED, range=[0, 1.05], zeroline=False),
                font=dict(family='Inter')
            )
            st.plotly_chart(fig3, use_container_width=True, config={'displayModeBar': False})
            
            # Breakdown Lines
            fig4 = go.Figure()
            fig4.add_trace(go.Scatter(x=df['step'], y=df['cost_score'], name='Cost', line=dict(color=COLOR_WARN, width=2, dash='dot'), hovertemplate="%{y:.2f}"))
            fig4.add_trace(go.Scatter(x=df['step'], y=df['carbon_score'], name='Eco', line=dict(color=COLOR_SUCCESS, width=2), hovertemplate="%{y:.2f}"))
            fig4.add_trace(go.Scatter(x=df['step'], y=df['stability_score'], name='Grid', line=dict(color=COLOR_PURPLE, width=2), hovertemplate="%{y:.2f}"))
            
            fig4.update_layout(
                title=dict(text="OBJECTIVE BREAKDOWN", font=dict(color=COLOR_MUTED, size=12, family='IBM Plex Sans')),
                height=210, margin=dict(l=10, r=10, t=35, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color=COLOR_MUTED, size=12)),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(gridcolor=COLOR_GRID, color=COLOR_MUTED, zeroline=False),
                yaxis=dict(gridcolor=COLOR_GRID, color=COLOR_MUTED, range=[0, 1.05], zeroline=False),
                font=dict(family='Inter'),
                hovermode="x unified"
            )
            st.plotly_chart(fig4, use_container_width=True, config={'displayModeBar': False})
        else:
            st.info("Initiate simulation to view live performance data.")
            st.markdown("<div style='height: 380px;'></div>", unsafe_allow_html=True)

# ─── PANEL 3: CARBON & TRAINING ───
with col_emissions:
    with st.container(border=True):
        st.markdown('<div class="panel-title">🌱 Eco Constraints</div>', unsafe_allow_html=True)
        st.markdown('<p class="panel-subtitle">Carbon limits and model convergence.</p>', unsafe_allow_html=True)
        
        # Carbon Budget Gauge
        max_budget = st.session_state.env.get_task_config(st.session_state.current_task)['carbon_budget']
        current_budget = state.carbon_budget_remaining
        is_strict = st.session_state.env.get_task_config(st.session_state.current_task)['carbon_strict']
        
        budget_color = COLOR_SUCCESS if current_budget > max_budget * 0.2 else COLOR_DANGER
        if current_budget < 0: budget_color = "#8b0000"
        
        fig5 = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = max(0, current_budget),
            number = {'valueformat': ".0f", 'font': {'color': COLOR_TEXT, 'size': 28, 'family': 'IBM Plex Sans'}},
            title = {'text': f"Carbon Budget (kgCO2) {'STRICT' if is_strict else ''}", 'font': {'size': 14, 'color': COLOR_MUTED}},
            gauge = {
                'axis': {'range': [0, max_budget], 'tickwidth': 1, 'tickcolor': COLOR_GRID},
                'bar': {'color': budget_color, 'thickness': 0.25},
                'bgcolor': "rgba(0,0,0,0)",
                'borderwidth': 0,
                'steps': [
                    {'range': [0, max_budget * 0.2], 'color': "rgba(255, 75, 75, 0.15)"}
                ]
            }
        ))
        fig5.update_layout(height=180, margin=dict(l=25, r=25, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)", font=dict(family='Inter'))
        st.plotly_chart(fig5, use_container_width=True, config={'displayModeBar': False})
        
        # Training Convergence
        st.markdown("<div style='font-size: var(--fs-sm); color: #94a3b8; margin-top: 15px; margin-bottom: 5px; font-weight: 600; text-transform: uppercase; letter-spacing: 1px;'>🧠 GRPO Training Convergence</div>", unsafe_allow_html=True)
        curve_data = load_reward_curve()
        if not curve_data and os.path.exists("training_metrics.json"):
            with open("training_metrics.json", "r") as f:
                curve_data = json.load(f)

        if curve_data:
            df_curve = pd.DataFrame(curve_data)
            fig6 = go.Figure()
            fig6.add_trace(go.Scatter(
                x=df_curve['step'], y=df_curve['reward'], mode='lines', 
                line=dict(color=COLOR_PRIMARY, width=2),
                fill='tozeroy', fillcolor='rgba(0, 242, 254, 0.08)'
            ))
            fig6.update_layout(
                height=190, margin=dict(l=10, r=10, t=10, b=20),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(gridcolor=COLOR_GRID, color=COLOR_MUTED, title=dict(text="TRAINING STEPS", font=dict(size=12)), zeroline=False),
                yaxis=dict(gridcolor=COLOR_GRID, color=COLOR_MUTED, title=dict(text="REWARD", font=dict(size=12)), zeroline=False),
                font=dict(family='Inter')
            )
            st.plotly_chart(fig6, use_container_width=True, config={'displayModeBar': False})
        else:
            if os.path.exists("docs/reward_curve.png"):
                st.image("docs/reward_curve.png", caption="Historical Training Performance")
            else:
                st.info("Convergence telemetry unavailable.")

st.markdown("""
<div class="footer">
    Built with <b>PyTorch</b>, <b>TRL</b> and <b>OpenEnv</b>. Source on <a href="https://github.com/DivyankLosse/EcoGrid" target="_blank" rel="noopener">GitHub</a>.
</div>
""", unsafe_allow_html=True)

# ─── STYLING ───
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

    :root {
        --ink: #0c1016;
        --paper: #131923;
        --text: #e9edf2;
        --muted: #8d97a6;
        --line: rgba(255, 255, 255, 0.09);
        --accent: #b6f36b;
        --serif: 'Fraunces', Georgia, serif;
        --sans: 'IBM Plex Sans', system-ui, sans-serif;
        --fs-xl: clamp(3.5rem, 11vw, 9rem);
        --fs-lg: clamp(1.4rem, 2.6vw, 2.1rem);
        --fs-md: 1rem;
        --fs-sm: 0.8125rem;
        --hero-bg: var(--ink);
    }

    .stApp { background: var(--ink); color: var(--text); font-family: var(--sans); }
    .stApp h1, .stApp h2, .stApp h3 { font-family: var(--serif); font-weight: 400; color: var(--text); }
    .stApp a:focus-visible, .stButton > button:focus-visible { outline: 2px solid var(--accent); outline-offset: 3px; }

    .eg-nav {
        display: flex; justify-content: space-between; align-items: center;
        padding: 1.1rem 0; border-bottom: 1px solid var(--line);
    }
    .eg-mark { font-family: var(--serif); font-size: var(--fs-lg); color: var(--text); }
    .eg-links { display: flex; gap: 1.75rem; }
    .eg-links a, .eg-cta { font-size: var(--fs-sm); color: var(--muted); text-decoration: none; letter-spacing: 0.02em; }
    .eg-links a:hover { color: var(--text); }

    [data-testid="stHeader"] { background: var(--ink); }
    .eg-hero {
        width: 100%; min-height: 78vh; padding: 3rem 0 2.5rem; box-sizing: border-box;
        background: var(--hero-bg);
        display: flex; flex-direction: column; justify-content: space-between; gap: 3rem;
    }
    .stApp .eg-title { margin: 0; font-size: var(--fs-xl); line-height: 0.92; letter-spacing: -0.03em; white-space: nowrap; }
    .eg-row { display: flex; justify-content: space-between; align-items: flex-end; gap: 2rem; flex-wrap: wrap; }
    .eg-lede { margin: 0; max-width: 32ch; font-size: var(--fs-lg); line-height: 1.35; color: var(--muted); }
    .stApp .eg-cta, .stApp .eg-cta:hover, .stApp .eg-cta:visited {
        color: var(--ink); background: var(--accent); padding: 0.85rem 1.2rem; border-radius: 2px;
        font-weight: 600; text-decoration: none; font-size: var(--fs-sm); white-space: nowrap;
    }
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] span { color: var(--text); }

    .eg-pre {
        position: fixed; inset: 0; z-index: 9999; background: var(--ink);
        display: flex; align-items: center; justify-content: center;
        font-family: var(--serif); font-size: var(--fs-lg); color: var(--text);
        animation: egPre 0.9s ease forwards;
    }
    @keyframes egPre { 0%, 65% { opacity: 1; visibility: visible; } 100% { opacity: 0; visibility: hidden; } }
    .eg-rise { opacity: 0; transform: translateY(24px); animation: egRise 0.9s cubic-bezier(0.22, 1, 0.36, 1) var(--d, 0.9s) forwards; }
    @keyframes egRise { to { opacity: 1; transform: none; } }

    [data-testid="stVerticalBlock"] > [style*="flex-direction: column;"] > [data-testid="stVerticalBlock"] {
        background: var(--paper) !important;
        border: 1px solid var(--line) !important;
        border-radius: 8px !important;
        padding: 1.5rem !important;
    }

    .panel-title { font-family: var(--serif); font-size: var(--fs-md); font-weight: 600; color: var(--text); margin-bottom: 0.4rem; }
    .panel-subtitle { font-size: var(--fs-sm); color: var(--muted); margin-bottom: 1.25rem; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 500; }
    .metric-card { border: 1px solid var(--line); padding: 1.1rem; border-radius: 6px; margin-bottom: 1rem; }
    .metric-label { color: var(--muted); font-size: var(--fs-sm); text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 6px; display: block; }
    .metric-value { color: var(--text); font-family: var(--serif); font-size: var(--fs-lg); line-height: 1; }

    [data-testid="stSidebar"] { background: var(--paper) !important; border-right: 1px solid var(--line); }
    .stButton > button {
        background: transparent; border: 1px solid var(--line); color: var(--text);
        border-radius: 4px; font-family: var(--sans); font-weight: 500;
        font-size: var(--fs-sm); padding: 0.7rem 1rem;
    }
    .stButton > button:hover { border-color: var(--accent); color: var(--accent); }
    div[data-baseweb="select"] > div, input[type="text"] { background-color: var(--ink) !important; border: 1px solid var(--line) !important; border-radius: 4px !important; }
    [data-testid="stMarkdownContainer"] p { font-size: var(--fs-md); line-height: 1.6; }

    .footer { padding: 3rem 0 2rem; color: var(--muted); font-size: var(--fs-sm); border-top: 1px solid var(--line); margin-top: 4rem; }
    .footer b { color: var(--text); font-weight: 500; }
    .footer a { color: var(--muted); }

    @media (max-width: 768px) {
        .eg-links { gap: 1rem; }
        .eg-hero { min-height: 70vh; padding: 2.5rem 0 2rem; }
        .stApp .eg-title { white-space: normal; }
        .eg-row { flex-direction: column; align-items: stretch; }
        .eg-lede { max-width: none; }
        .eg-cta { text-align: center; }
    }

    @media (prefers-reduced-motion: reduce) {
        .eg-pre { display: none; }
        .eg-rise { opacity: 1; transform: none; animation: none; }
    }
    </style>
""", unsafe_allow_html=True)
