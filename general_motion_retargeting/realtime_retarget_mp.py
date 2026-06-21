# file: realtime_retarget_mp.py
from multiprocessing import Process, Array, Value, Event
import numpy as np
import time
import atexit

from general_motion_retargeting.optitrack_vendor.NatNetClient import setup_optitrack
from general_motion_retargeting import GeneralMotionRetargeting as GMR


class MocapRetargeter:
    """Main-process handle to read the latest qpos and stop the worker process."""
    def __init__(self, proc, buf_full_qpos, ts, ready_evt, stop_evt, dof_full):
        self._proc = proc
        self._buf = buf_full_qpos
        self._ts = ts
        self._ready = ready_evt
        self._stop = stop_evt
        self._dof_full = dof_full

    def is_ready(self) -> bool:
        """Returns True if at least one frame has been written by the worker."""
        return self._ready.is_set()

    def latest_full_qpos(self):
        """Return (full_qpos, timestamp). full_qpos is float32 numpy array of length dof_full (includes root 7)."""
        with self._buf.get_lock():
            arr = np.frombuffer(self._buf.get_obj(), dtype=np.float32, count=self._dof_full).copy()
        return arr, float(self._ts.value)

    def latest_lower_qpos(self):
        """Return (qpos[7:], timestamp), typically used by TrackPolicy as reference joint positions."""
        full, ts = self.latest_full_qpos()
        return full[7:], ts

    def stop(self, timeout: float = 2.0):
        """Gracefully stop the worker process."""
        if self._proc.is_alive():
            self._stop.set()
            self._proc.join(timeout=timeout)
        if self._proc.is_alive():
            self._proc.terminate()


def _retarget_worker(buf, ts, ready_evt, stop_evt,
                     server_ip, client_ip, robot, use_multicast, actual_human_height):
    """
    Worker process: runs OptiTrack + GMR loop and writes the latest qpos into shared memory.
    """
    client = setup_optitrack(
        server_address=server_ip,
        client_address=client_ip,
        use_multicast=use_multicast,
    )
    if not client:
        # If setup fails, just exit (ready will remain unset).
        return

    retarget = GMR(
        src_human="fbx",
        tgt_robot=robot,
        actual_human_height=actual_human_height,
    )

    wrote_once = False
    while not stop_evt.is_set():
        # You can switch to client.get_frame() if that matches your pipeline.
        frame = client.get_frame_upgraded()
        if frame is None:
            time.sleep(0.001)
            continue

        qpos = retarget.retarget(frame)
        qpos = np.asarray(qpos, dtype=np.float32)

        # Write the full qpos into the shared buffer.
        with buf.get_lock():
            mv = np.frombuffer(buf.get_obj(), dtype=np.float32, count=qpos.size)
            mv[:] = qpos
        ts.value = time.time()

        if not wrote_once:
            ready_evt.set()
            wrote_once = True

        # Yield to scheduler; adjust/remove if you need ultra-high rates.
        time.sleep(0.0)


def start_realtime_retarget(server_ip: str,
                            client_ip: str,
                            robot: str = "unitree_g1",
                            use_multicast: bool = False,
                            dof_full: int = 7 + 23,
                            actual_human_height: float = 1.6) -> MocapRetargeter:
    """
    Launch the worker process and return a MocapRetargeter.
    dof_full = 7 (root) + lower DOF. Default assumes 23 lower joints (7+23=30).
    """
    buf = Array('f', dof_full, lock=True)
    ts = Value('d', 0.0)
    ready_evt = Event()
    stop_evt = Event()

    p = Process(
        target=_retarget_worker,
        args=(buf, ts, ready_evt, stop_evt,
              server_ip, client_ip, robot, use_multicast, actual_human_height),
        daemon=True,
    )
    p.start()

    handle = MocapRetargeter(p, buf, ts, ready_evt, stop_evt, dof_full)
    atexit.register(lambda: handle.stop(timeout=0.5))
    return handle
