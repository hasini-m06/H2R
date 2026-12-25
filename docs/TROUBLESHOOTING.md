# Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `codered` says Node.js is not installed | no Node, and winget is missing | install Node 20+ from nodejs.org, run `codered` again |
| The Studio opens a blank window | pages opened from `file://` | always start with `codered` or `npm start`; double-clicking the HTML files does not work |
| "Generate dataset" says packages are missing | the Python environment was not created | install Python 3.12, delete `studio/tools/groot_export/.venv`, run `codered` again; or set `CODE_RED_PYTHON` |
| `pytest` fails with `PermissionError` on `pytest-of-<user>` | the system temp folder is locked | `pytest --basetemp=.pytest-tmp` |
| Webcam views show no camera | the camera is in use, or it is an IR camera | close other camera apps; the app skips IR cameras and says which one it opened |
| `setup.sh` stops at the GPU check | no NVIDIA driver visible | `nvidia-smi` must work first; install the driver, reboot |
| `setup.sh` stops at the licence | `YES` was not typed | read the Isaac Sim licence, run again and type `YES` |
| Isaac takes many minutes on first start | shader cache and asset download | normal on the first run; later starts are faster |
| `Pink IK is not installed for this Python` on Windows | Pinocchio has no Windows wheel | use Linux, or try the unverified conda-forge route in `isaac/README.md#windows` |
| Out of memory while recording | `--record` keeps every frame in memory (~7 GB per 30 seeds) | split the seed range |
| Robot assets fail to download in Isaac | first run fetches from NVIDIA's servers | check the internet connection and run again |
| `torch cannot see the GPU` at the end of setup | driver / CUDA mismatch | update the NVIDIA driver to one that supports CUDA 12.8 |
