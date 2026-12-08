"""Streamlit authentication page (Sign In and Create Account)."""

import streamlit as st
from database import authenticate_user, create_user, create_workspace


def render_auth_page() -> None:
    """Render Sign In and Create Account tabs and populate session state on login."""
    st.title("🤖 AI Knowledge Hub")
    st.caption("Sign in or create an account to access your personal AI workspaces and search history.")

    tab_login, tab_signup = st.tabs(["🔐 Sign In", "✨ Create Account"])

    with tab_login:
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign In", use_container_width=True)
            if submitted:
                user = authenticate_user(username, password)
                if user:
                    st.session_state.user = user
                    st.session_state.authenticated = True
                    st.rerun()
                else:
                    st.error("Invalid username or password.")

    with tab_signup:
        with st.form("signup_form"):
            new_username = st.text_input("Choose a Username")
            new_password = st.text_input("Create a Password (min 4 chars)", type="password")
            confirm_password = st.text_input("Confirm Password", type="password")
            initial_workspace = st.text_input("Initial Workspace Name", value="My Workspace")
            signup_submitted = st.form_submit_button("Create Account", use_container_width=True)

            if signup_submitted:
                if not new_username.strip() or not new_password:
                    st.error("Please fill in all required fields.")
                elif new_password != confirm_password:
                    st.error("Passwords do not match.")
                elif len(new_password) < 4:
                    st.error("Password must be at least 4 characters long.")
                else:
                    ok, msg = create_user(new_username, new_password)
                    if ok:
                        user = authenticate_user(new_username, new_password)
                        ws_name = initial_workspace.strip()
                        if user and ws_name and ws_name != "Default Workspace":
                            create_workspace(user["id"], ws_name, "Primary workspace")
                        st.success(f"{msg} Please switch to the 'Sign In' tab to log in.")
                    else:
                        st.error(msg)
