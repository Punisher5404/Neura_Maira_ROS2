# External Backup Required

This GitHub archive is not a complete WSL system image. Before deleting the WSL distribution, create a separate WSL export or equivalent full-disk backup.

The following items are intentionally not guaranteed to be uploaded to GitHub:

| Size | Original Path | Reason |
| ---: | --- | --- |
| 316 MB | `/home/zaryab_khan/neura_maira_framework_handover_20260616_1347.zip` | Large home-directory framework handover zip; keep in WSL export or external storage |
| 6.3 MB | `/home/zaryab_khan/yolov8n.pt` | General YOLO base model outside the workspace; reproducible/downloadable model, not project-specific trained weight |
| varies | `/home/zaryab_khan/.ssh` | Private SSH keys must never be committed |
| varies | `/home/zaryab_khan/.bash_history`, browser/app credentials, token files | Private credentials and shell history must never be committed |
| varies | raw datasets, ROS bags, large repeated logs | Too large or runtime-specific for source archive unless separately selected |
| varies | `build/`, `install/`, `log/`, `.venv/`, `.venv_pre_ros_1773373878/` | Generated build/runtime or Python environment output |

The known trained detector files from `/home/zaryab_khan/models/tools` are copied into the repository at `models/tools/`.

