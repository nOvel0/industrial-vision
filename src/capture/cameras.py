"""List Linux video capture nodes without starting a stream or importing OpenCV."""

import errno
from pathlib import Path
import struct
import sys


def is_camera(device: Path) -> bool:
    import fcntl

    # Linux videodev2.h, VIDIOC_QUERYCAP on riscv64 and x86_64.
    # A UVC camera can also expose a metadata-only /dev/videoN node.
    info = bytearray(104)
    try:
        with device.open("rb", buffering=0) as stream:
            fcntl.ioctl(stream, 0x80685600, info)
    except OSError as exc:
        # Docker can give the process the video group even if the host user lacks it.
        if exc.errno not in (errno.EACCES, errno.EBUSY, errno.EPERM):
            return False
        try:
            return (Path("/sys/class/video4linux") / device.name / "index").read_text().strip() == "0"
        except OSError:
            return False
    caps, node_caps = struct.unpack_from("=II", info, 84)
    if caps & 0x80000000:  # V4L2_CAP_DEVICE_CAPS
        caps = node_caps
    return bool(caps & 0x1001) and not (caps & 0xC000)  # capture, excluding memory-to-memory codecs


def camera_indices() -> list[int]:
    if sys.platform != "linux":
        return []
    return sorted(int(path.name[5:]) for path in Path("/dev").glob("video[0-9]*")
                  if path.name[5:].isdecimal() and path.is_char_device() and is_camera(path))


if __name__ == "__main__":
    print(*camera_indices())
