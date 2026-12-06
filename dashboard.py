"""Streamlit entry point. Reads saved results and does not train models."""

from ui_methods import launch_cycle_dashboard

launch_cycle_dashboard(start_server=True)
