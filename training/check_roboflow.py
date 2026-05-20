import os
from roboflow import Roboflow

api_key = "S7sbWARsgaJwYkw0GeXH"
rf = Roboflow(api_key=api_key)

try:
    workspace = rf.workspace("cv-fast-s-workspace")
    project = workspace.project("snapcal")
    version = project.version(1)
    print(f"Project found: {project.name}")
    print(f"Version found: {version.version}")
except Exception as e:
    print(f"Error: {e}")
