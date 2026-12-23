# M3 captured frame

`m3_desktop.bgrx` is a real 1280×720 desktop capture from the local X11 display,
taken on 2026-12-24 during M3 integration. It shows the M3 task and track reports.
It contains tightly packed B,G,R,X bytes (pitch 5120, 3,686,400 bytes).
SHA-256: `dd68ffeafb6efec6895449582518804d3d398d68ea725edee394b813f82d6ac4`.

Capture used FFmpeg x11grab directly to rawvideo (`bgr0`); the runtime reads raw
bytes and never encodes or decodes PNG. The stored frame makes CTest reproducible
without requiring a desktop session. It is not a live capture driver. MockActuator
reconciliation uses simulated post-action evidence, not a changed desktop image.
