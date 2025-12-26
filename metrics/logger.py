import os
import json
import time
import uuid
import socket
import subprocess
from typing import Optional, Dict, Any

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    SummaryWriter = None


class ExperimentLogger:
    def __init__(
        self,
        log_dir: str = "results",
        experiment_name: Optional[str] = None,
        hyperparams: Optional[Dict[str, Any]] = None,
        use_tensorboard: bool = True,
    ):
        self.start_time = time.time()
        self.experiment_id = str(uuid.uuid4())
        self.experiment_name = experiment_name or f"exp_{int(self.start_time)}"
        self.log_dir = os.path.join(log_dir, self.experiment_name)
        os.makedirs(self.log_dir, exist_ok=True)

        self.jsonl_path = os.path.join(self.log_dir, f"{self.experiment_name}.jsonl")
        self.meta_path = os.path.join(self.log_dir, f"{self.experiment_name}_meta.json")

        self._writer = None
        if use_tensorboard and SummaryWriter is not None:
            try:
                self._writer = SummaryWriter(log_dir=self.log_dir)
            except Exception:
                self._writer = None

        # open file handle
        self._f = open(self.jsonl_path, "a", encoding="utf-8")

        self._write_metadata(hyperparams or {})

    def _get_git_commit(self):
        try:
            commit = (
                subprocess.check_output(["git", "rev-parse", "--verify", "HEAD"]) .decode().strip()
            )
            return commit
        except Exception:
            return None

    def _write_metadata(self, hyperparams: Dict[str, Any]):
        meta = {
            "experiment_id": self.experiment_id,
            "experiment_name": self.experiment_name,
            "start_time": self.start_time,
            "host": socket.gethostname(),
            "git_commit": self._get_git_commit(),
            "hyperparams": hyperparams,
        }
        # include requirements.txt if present
        req_path = os.path.join(os.getcwd(), "requirements.txt")
        if os.path.exists(req_path):
            try:
                with open(req_path, "r", encoding="utf-8") as r:
                    meta["requirements_txt"] = r.read()
            except Exception:
                pass

        try:
            with open(self.meta_path, "w", encoding="utf-8") as mf:
                json.dump(meta, mf, indent=2)
        except Exception:
            pass

    def log(self, record: Dict[str, Any]):
        # enrich record
        record_out = dict(record)
        record_out.setdefault("experiment_id", self.experiment_id)
        record_out.setdefault("experiment_name", self.experiment_name)
        record_out.setdefault("timestamp", time.time())

        try:
            self._f.write(json.dumps(record_out, default=str) + "\n")
            self._f.flush()
        except Exception:
            pass

        # send scalars to tensorboard
        if self._writer is not None:
            step = None
            if "episode" in record_out:
                step = int(record_out["episode"])
            elif "total_steps" in record_out:
                step = int(record_out["total_steps"])

            for k, v in record_out.items():
                if k in ("experiment_id", "experiment_name", "timestamp"):
                    continue
                try:
                    # try to convert to float
                    val = float(v)
                except Exception:
                    continue
                if step is not None:
                    try:
                        self._writer.add_scalar(k, val, global_step=step)
                    except Exception:
                        pass
                else:
                    try:
                        self._writer.add_scalar(k, val)
                    except Exception:
                        pass

    def log_episode(self, episode: int, episode_reward: float, **kwargs):
        rec = {"event": "episode", "episode": int(episode), "episode_reward": float(episode_reward)}
        rec.update(kwargs)
        self.log(rec)

    def log_checkpoint(self, checkpoint_path: str, **kwargs):
        rec = {"event": "checkpoint", "checkpoint_path": checkpoint_path}
        rec.update(kwargs)
        self.log(rec)

    def close(self):
        try:
            if self._writer is not None:
                self._writer.close()
        except Exception:
            pass
        try:
            if not self._f.closed:
                self._f.close()
        except Exception:
            pass
