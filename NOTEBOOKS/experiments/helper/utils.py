"""
Get user name and email from git configuration for generating reports
and stored model's name for experiment tracking
"""
import subprocess

def get_git_info():
    '''
    Get user name and email from git configuration.
    Returns a dictionary with keys "user_name" and "user_email".
    If git configuration is not available, returns None for both.
    '''
    try:
        user_name = subprocess.check_output(["git", "config", "user.name"]).decode().strip()
        user_email = subprocess.check_output(["git", "config", "user.email"]).decode().strip()
        return {"user_name": user_name, "user_email": user_email}
    except:
        return {"user_name": None, "user_email": None}

